"""Compare rendered step counts with the 8-step PCM and input text."""

import argparse
import json
import statistics
import unicodedata
import wave
from pathlib import Path

import av
import faster_whisper
import numpy as np
from faster_whisper import WhisperModel

from benchmark import sha256

FFT_SIZE = 1024
HOP = 256
MEL_BANDS = 64


def normalized(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text).casefold()
        if unicodedata.category(ch)[0] in ("L", "N", "M")
    )


def edit_distance(expected, actual):
    row = list(range(len(actual) + 1))
    for i, a in enumerate(expected, start=1):
        next_row = [i]
        for j, b in enumerate(actual):
            next_row.append(min(row[j] + (a != b), row[j + 1] + 1, next_row[j] + 1))
        row = next_row
    return row[-1]


def read_pcm(directory, condition):
    path = directory / condition["pcm_file"]
    if sha256(path) != condition["pcm_sha256"]:
        raise ValueError(f"PCM hash differs for {path}")
    pcm = np.fromfile(path, dtype="<f4")
    if len(pcm) != condition["samples"] or not np.isfinite(pcm).all():
        raise ValueError(f"invalid PCM in {path}")
    return pcm


def asr_input(pcm, rate):
    frame = av.AudioFrame.from_ndarray(pcm.reshape(1, -1), format="fltp", layout="mono")
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
    frames = resampler.resample(frame) + resampler.resample(None)
    return np.concatenate([f.to_ndarray()[0] for f in frames])


def transcribe(model, pcm, rate, language):
    segments, _ = model.transcribe(
        asr_input(pcm, rate), language=language, beam_size=5, temperature=0.0,
        condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments)


def mel_filters(rate):
    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edges_mel = np.linspace(mel(80), mel(16000), MEL_BANDS + 2)
    edges_hz = 700 * (10 ** (edges_mel / 2595) - 1)
    low, center, high = edges_hz[:-2], edges_hz[1:-1], edges_hz[2:]
    hz = np.fft.rfftfreq(FFT_SIZE, 1 / rate)[:, np.newaxis]
    return np.maximum(0, np.minimum((hz - low) / (center - low), (high - hz) / (high - center)))


def mel_power(pcm, filters):
    frames = np.lib.stride_tricks.sliding_window_view(pcm, FFT_SIZE)[::HOP]
    spectrum = np.fft.rfft(frames * np.hanning(FFT_SIZE), axis=-1)
    return (spectrum.real ** 2 + spectrum.imag ** 2) @ filters


def compare_audio(pcm, ref, bands, ref_bands):
    if len(pcm) != len(ref):
        raise ValueError("duration changed between step counts")
    floor = float(ref_bands.max()) * 1e-6
    active = ref_bands.sum(axis=1) >= ref_bands.sum(axis=1).max() * 1e-4
    ref_db = 10 * np.log10(np.maximum(ref_bands[active], floor))
    candidate_db = 10 * np.log10(np.maximum(bands[active], floor))
    diff = pcm.astype(np.float64) - ref
    return {
        "relative_pcm_rmse_vs_8": float(np.linalg.norm(diff) / np.linalg.norm(ref)),
        "peak_abs_pcm_error_vs_8": float(np.max(np.abs(diff))),
        "log_mel_rmse_db_vs_8": float(np.sqrt(np.mean((candidate_db - ref_db) ** 2))),
        "rms_level_delta_db_vs_8": float(20 * np.log10(np.linalg.norm(pcm) / np.linalg.norm(ref))),
        "samples_at_or_above_full_scale": int(np.count_nonzero(np.abs(pcm) >= 1.0)),
    }


def write_wav(path, pcm, rate):
    samples = np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, rate, len(samples), "NONE", "not compressed"))
        out.writeframes(samples.tobytes())


def evaluate_case(case, steps, args, asr):
    conditions = {row["steps"]: row for row in case["conditions"]}
    if sorted(conditions) != steps:
        raise ValueError(f"incomplete timing results for {case['id']}")
    reference = conditions[8]
    ref = read_pcm(args.pcm_dir, reference)
    rate = reference["sample_rate"]
    filters = mel_filters(rate)
    ref_bands = mel_power(ref, filters)
    ref_transcript = transcribe(asr, ref, rate, case["language"])
    expected = normalized(case["text"])
    normalized_ref = normalized(ref_transcript)
    for row in case["conditions"]:
        is_reference = row["steps"] == 8
        pcm = ref if is_reference else read_pcm(args.pcm_dir, row)
        bands = ref_bands if is_reference else mel_power(pcm, filters)
        transcript = ref_transcript if is_reference else transcribe(asr, pcm, rate, case["language"])
        decoded = normalized(transcript)
        errors = edit_distance(expected, decoded)
        audio = compare_audio(pcm, ref, bands, ref_bands)
        row["quality"] = {
            **audio,
            "asr_transcript": transcript,
            "asr_char_edits": errors,
            "input_chars": len(expected),
            "asr_cer": errors / len(expected),
            "asr_char_edits_vs_8_transcript": edit_distance(normalized_ref, decoded),
        }
        if args.wav_dir:
            write_wav(args.wav_dir / f'{case["id"]}-{row["steps"]}.wav', pcm, rate)
    print(f'{case["id"]}: ' + ", ".join(
        f'{row["steps"]}={row["quality"]["asr_char_edits"]} edits'
        for row in case["conditions"]), flush=True)


def summarize(cases, steps):
    median = statistics.median
    result = []
    for step in steps:
        pairs = [(next(row for row in case["conditions"] if row["steps"] == step),
                  next(row for row in case["conditions"] if row["steps"] == 8)) for case in cases]
        rows = [row for row, _ in pairs]
        cer_deltas = [row["quality"]["asr_char_edits"] - ref["quality"]["asr_char_edits"]
                      for row, ref in pairs]
        spectral_errors = [row["quality"]["log_mel_rmse_db_vs_8"] for row in rows]
        result.append({
            "steps": step,
            "case_count": len(rows),
            "case_median_first_ms": median(row["first_ms"] for row in rows),
            "case_median_repeat_ms": {
                p: median(row["repeat_ms"][p] for row in rows) for p in ("median", "p95")
            },
            "case_median_repeat_rtf": {
                p: median(row["repeat_rtf"][p] for row in rows) for p in ("median", "p95")
            },
            "case_median_repeat_speed_ratio_vs_8": {
                p: median(ref["repeat_ms"][p] / row["repeat_ms"][p] for row, ref in pairs)
                for p in ("median", "p95")
            },
            "asr_char_edits": sum(row["quality"]["asr_char_edits"] for row in rows),
            "asr_input_chars": sum(row["quality"]["input_chars"] for row in rows),
            "asr_cer": sum(row["quality"]["asr_char_edits"] for row in rows)
                / sum(row["quality"]["input_chars"] for row in rows),
            "asr_cases_better_equal_worse_vs_8": [sum(x < 0 for x in cer_deltas),
                                                  sum(x == 0 for x in cer_deltas),
                                                  sum(x > 0 for x in cer_deltas)],
            "asr_cases_same_transcript_as_8": sum(
                row["quality"]["asr_char_edits_vs_8_transcript"] == 0 for row in rows
            ),
            "case_median_log_mel_rmse_db_vs_8": median(spectral_errors),
            "case_max_log_mel_rmse_db_vs_8": max(spectral_errors),
            "max_peak_working_set_bytes": max(
                (row["max_peak_working_set_bytes"] for row in rows
                 if row["max_peak_working_set_bytes"] is not None), default=None
            ),
        })
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timing", type=Path, required=True)
    ap.add_argument("--pcm-dir", type=Path, required=True)
    ap.add_argument("--whisper-model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--wav-dir", type=Path)
    args = ap.parse_args()
    report = json.loads(args.timing.read_text(encoding="utf-8"))
    if len(report["cases"]) != 16:
        raise ValueError("expected the 16 language × voice × length cases")
    if args.wav_dir:
        args.wav_dir.mkdir(parents=True, exist_ok=True)
    model_bin = args.whisper_model / "model.bin"
    if not model_bin.is_file():
        raise ValueError("provide a local CTranslate2 Whisper model directory")
    asr = WhisperModel(str(args.whisper_model), device="cpu", compute_type="int8",
                       cpu_threads=4, local_files_only=True)
    if not asr.model.is_multilingual:
        raise ValueError("the audio benchmark requires a multilingual ASR model")
    for case in report["cases"]:
        evaluate_case(case, report["steps"], args, asr)
    report["quality_protocol"] = {
        "reference_steps": 8,
        "asr": {"library": f"faster-whisper {faster_whisper.__version__}",
                "model_files_sha256": {path.name: sha256(path) for path in
                                       sorted(args.whisper_model.iterdir()) if path.is_file()},
                "compute_type": "int8",
                "rate": 16000, "forced_language": True, "beam_size": 5, "temperature": 0.0,
                "condition_on_previous_text": False},
        "cer_normalization": "Unicode NFKC then casefold, retaining letters, marks and numbers",
        "log_mel": {"fft": FFT_SIZE, "hop": HOP, "bands": MEL_BANDS, "hz": [80, 16000],
                    "power_floor_db_below_reference_peak": 60,
                    "gate_db_below_reference_frame_energy_peak": 40},
    }
    cases, steps = report["cases"], report["steps"]
    report["summary"] = {
        "all": summarize(cases, steps),
        "by_language": {lang: summarize([case for case in cases if case["language"] == lang], steps)
                        for lang in sorted({case["language"] for case in cases})},
        "by_length": {key: summarize([case for case in cases if case["length"] == key], steps)
                      for key in ("short", "long")},
        "by_voice": {key: summarize([case for case in cases if case["voice"] == key], steps)
                     for key in ("M1", "F1")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
