use std::cell::{Cell, RefCell, UnsafeCell};
use std::mem::MaybeUninit;
use std::ops::Range;
use std::rc::Rc;
use std::slice;

const ALIGNMENT: usize = 64;

/// Storage shared by disjoint scratch regions. The allocator runs on the
/// inference thread. Workers receive only the slices for their jobs.
pub(super) struct Arena<T> {
    data: Box<[UnsafeCell<MaybeUninit<T>>]>,
    free: RefCell<Vec<Range<usize>>>,
    high_water: Cell<usize>,
}

impl<T> Arena<T> {
    pub(super) fn new(len: usize) -> Rc<Self> {
        assert!(size_of::<T>() != 0 && ALIGNMENT.is_multiple_of(size_of::<T>()));
        let extra = ALIGNMENT / size_of::<T>();
        let mut data = Vec::with_capacity(len + extra);
        data.resize_with(len + extra, || UnsafeCell::new(MaybeUninit::uninit()));
        let data = data.into_boxed_slice();
        let start = data.as_ptr().align_offset(ALIGNMENT);
        assert!(start <= extra);
        let mut free = Vec::with_capacity(64);
        free.push(start..start + len);
        Rc::new(Self {
            data,
            free: RefCell::new(free),
            high_water: Cell::new(start),
        })
    }

    pub(super) fn take(self: &Rc<Self>, len: usize) -> Option<Region<T>>
    where
        T: Copy + Default,
    {
        self.take_with_zero(len, true)
    }

    /// Reserve a region whose slots are valid initialized `T` values (previous scratch contents
    /// are NOT re-zeroed). Callers MUST overwrite all elements they expose or read.
    pub(super) fn take_dirty(self: &Rc<Self>, len: usize) -> Option<Region<T>>
    where
        T: Copy + Default,
    {
        self.take_with_zero(len, false)
    }

    fn take_with_zero(self: &Rc<Self>, len: usize, zero: bool) -> Option<Region<T>>
    where
        T: Copy + Default,
    {
        if len == 0 {
            return None;
        }
        let alignment = ALIGNMENT / size_of::<T>();
        let reserved = len.div_ceil(alignment) * alignment;
        let mut free = self.free.borrow_mut();
        let index = free.iter().position(|span| span.len() >= reserved)?;
        let start = free[index].start;
        free[index].start += reserved;
        if free[index].is_empty() {
            free.remove(index);
        }
        drop(free);
        let region = Region {
            arena: Rc::clone(self),
            start,
            len,
            reserved,
        };
        // Maintain the invariant that every slot below `high_water` is initialized.
        let hw = self.high_water.get();
        let end = start + reserved;
        let base = self.data.as_ptr();
        if end > hw {
            for i in hw..end {
                unsafe {
                    let ptr: *mut T = UnsafeCell::raw_get(base.add(i)).cast();
                    ptr.write(T::default());
                }
            }
            self.high_water.set(end);
        }
        if zero {
            let need_zero = (start + len).min(hw).saturating_sub(start);
            let data = region.as_ptr();
            for i in 0..need_zero {
                unsafe { data.add(i).write(T::default()) };
            }
        }
        Some(region)
    }

    fn release(&self, mut span: Range<usize>) {
        let mut free = self.free.borrow_mut();
        let mut index = free.partition_point(|range| range.start < span.start);
        if index > 0 && free[index - 1].end == span.start {
            index -= 1;
            span.start = free.remove(index).start;
        }
        if index < free.len() && span.end == free[index].start {
            span.end = free.remove(index).end;
        }
        free.insert(index, span);
    }
}

pub(super) struct Region<T> {
    arena: Rc<Arena<T>>,
    start: usize,
    len: usize,
    reserved: usize,
}

impl<T> Region<T> {
    fn as_ptr(&self) -> *mut T {
        // UnsafeCell and MaybeUninit preserve the size and alignment of T.
        unsafe { UnsafeCell::raw_get(self.arena.data.as_ptr().add(self.start)).cast() }
    }

    pub(super) fn samples(&self) -> &[T] {
        // The span remains reserved and initialized until this Region drops.
        unsafe { slice::from_raw_parts(self.as_ptr(), self.len) }
    }

    pub(super) fn samples_mut(&mut self) -> &mut [T] {
        // An exclusive borrow of the region permits a mutable borrow of its
        // span. Other live regions occupy disjoint spans.
        unsafe { slice::from_raw_parts_mut(self.as_ptr(), self.len) }
    }
}

impl<T> Drop for Region<T> {
    fn drop(&mut self) {
        self.arena.release(self.start..self.start + self.reserved);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn released_regions_merge_without_touching_live_data() {
        let arena = Arena::<f32>::new(128);
        let mut first = arena.take(31).unwrap();
        let middle = arena.take(32).unwrap();
        let last = arena.take(64).unwrap();
        first.samples_mut().fill(7.0);
        assert_eq!(first.as_ptr().addr() % ALIGNMENT, 0);
        assert!(arena.take(1).is_none());

        drop(middle);
        drop(last);
        let merged = arena.take(96).unwrap();
        assert_eq!(merged.samples(), &[0.0; 96]);
        assert_eq!(first.samples(), &[7.0; 31]);

        drop(merged);
        drop(first);
        let dirty = arena.take_dirty(128).unwrap();
        // Previously written slots remain valid initialized f32 values without re-zeroing.
        assert_eq!(dirty.samples()[0], 7.0);
        assert!(dirty.samples().iter().all(|v| v.is_finite()));
    }
}
