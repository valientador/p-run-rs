use std::ops::{Deref, DerefMut};

const INLINE: usize = 6;

/// Keeps common tensor ranks inline. Larger metadata lists retain their full
/// length so that operator and package validation can report the original error.
#[derive(Clone)]
pub(crate) enum Small<T> {
    Inline { len: usize, values: [T; INLINE] },
    Heap(Vec<T>),
}

pub(crate) type Shape = Small<usize>;

impl<T: Copy + Default> Small<T> {
    pub(super) fn repeated(value: T, len: usize) -> Self {
        if len <= INLINE {
            Self::Inline {
                len,
                values: [value; INLINE],
            }
        } else {
            Self::Heap(vec![value; len])
        }
    }

    pub(super) fn push(&mut self, value: T) {
        match self {
            Self::Inline { len, values } if *len < INLINE => {
                values[*len] = value;
                *len += 1;
            }
            Self::Inline { values, .. } => {
                let mut heap = Vec::with_capacity(INLINE * 2);
                heap.extend_from_slice(values);
                heap.push(value);
                *self = Self::Heap(heap);
            }
            Self::Heap(values) => values.push(value),
        }
    }
}

impl<T: Copy + Default> FromIterator<T> for Small<T> {
    fn from_iter<I: IntoIterator<Item = T>>(items: I) -> Self {
        let mut values = Self::repeated(T::default(), 0);
        values.extend(items);
        values
    }
}

impl<T: Copy + Default> Extend<T> for Small<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
        for item in items {
            self.push(item);
        }
    }
}

impl<T: Copy + Default, const N: usize> From<[T; N]> for Small<T> {
    fn from(values: [T; N]) -> Self {
        values.into_iter().collect()
    }
}

impl<T> Small<T> {
    pub(super) fn as_slice(&self) -> &[T] {
        self
    }
}

impl<T> Deref for Small<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Inline { len, values } => &values[..*len],
            Self::Heap(values) => values,
        }
    }
}

impl<T> DerefMut for Small<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        match self {
            Self::Inline { len, values } => &mut values[..*len],
            Self::Heap(values) => values,
        }
    }
}

impl<T: PartialEq> PartialEq for Small<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}
