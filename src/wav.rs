use crate::{Audio, Error, Result};
use std::io::Write;

/// Write the audio as a mono 16-bit PCM RIFF/WAVE stream.
pub fn write_pcm16(mut output: impl Write, audio: &Audio) -> Result<()> {
    let size = audio
        .samples
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|&n| n <= u32::MAX - 36)
        .ok_or_else(|| Error::new("audio exceeds WAV size limit"))?;
    let rate = audio
        .sample_rate
        .checked_mul(2)
        .ok_or_else(|| Error::new("invalid sample rate"))?;
    output.write_all(b"RIFF")?;
    output.write_all(&(size + 36).to_le_bytes())?;
    output.write_all(b"WAVEfmt ")?;
    output.write_all(&16u32.to_le_bytes())?;
    output.write_all(&1u16.to_le_bytes())?;
    output.write_all(&1u16.to_le_bytes())?;
    output.write_all(&audio.sample_rate.to_le_bytes())?;
    output.write_all(&rate.to_le_bytes())?;
    output.write_all(&2u16.to_le_bytes())?;
    output.write_all(&16u16.to_le_bytes())?;
    output.write_all(b"data")?;
    output.write_all(&size.to_le_bytes())?;
    for sample in &audio.samples {
        let pcm = (sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        output.write_all(&pcm.to_le_bytes())?;
    }
    output.flush()?;
    Ok(())
}
