"""Compare eight-step integer PCM with Float on the Step 3 corpus."""

import argparse
import json
import os
from pathlib import Path
import runpy
import statistics
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from benchmark import TEXT, sha256


def compare(metrics, asr, ref, pcm, case, rate):
    if not np.isfinite(ref).all() or not np.isfinite(pcm).all():
        raise ValueError("nonfinite PCM")
    filters = metrics["mel_filters"](rate)
    mel = metrics["mel_power"]
    quality = metrics["compare_audio"](pcm, ref, mel(pcm, filters), mel(ref, filters))
    normalize = metrics["normalized"]
    distance = metrics["edit_distance"]
    expected = normalize(case["text"])
    transcripts = [metrics["transcribe"](asr, audio, rate, case["language"]) for audio in (ref, pcm)]
    clips = int(np.count_nonzero(np.abs(ref) >= 1.0))
    if quality["samples_at_or_above_full_scale"] > clips:
        raise ValueError(f"additional full-scale samples in {case['id']}")
    return {
        **{key.replace("_vs_8", "_vs_float"): value for key, value in quality.items()},
        "float_samples_at_or_above_full_scale": clips,
        "sample_rate": rate,
        "samples": len(pcm),
        "input_chars": len(expected),
        "float_asr_transcript": transcripts[0],
        "integer_asr_transcript": transcripts[1],
        "float_asr_char_edits": distance(expected, normalize(transcripts[0])),
        "integer_asr_char_edits": distance(expected, normalize(transcripts[1])),
        "asr_char_edits_vs_float_transcript": distance(*(normalize(text) for text in transcripts)),
    }


def synthesize_pair(args, case, directory):
    paths = [directory / f"{mode}.f32" for mode in ("float", "asym")]
    env = {k: v for k, v in os.environ.items() if not k.startswith("PRUN_BENCH_")}
    env["PRUN_BENCH_SESSION"] = "1"
    reports = []
    for i, pcm in enumerate(paths):
        if i:
            env["PRUN_BENCH_INTEGER"] = "1"
        reports.append(json.loads(subprocess.check_output([
            args.native.resolve(), args.model, case["language"], case["voice"], "4",
            "0", "0", case["text"], pcm, "8",
        ], env=env, encoding="utf-8")))
    rate, samples = reports[0]["sample_rate"], reports[0]["samples"]
    if any((r["sample_rate"], r["samples"]) != (rate, samples) for r in reports):
        raise ValueError(f"integer audio geometry changed in {case['id']}")
    if any(path.stat().st_size != samples * 4 for path in paths):
        raise ValueError(f"invalid PCM length for {case['id']}")
    return paths, rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--whisper-model", type=Path, required=True)
    parser.add_argument("--wasm-pcm-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metrics = runpy.run_path(str(Path(__file__).with_name("evaluate-step-audio.py")))
    asr = metrics["WhisperModel"](str(args.whisper_model), device="cpu", compute_type="int8",
                                  cpu_threads=4, local_files_only=True)
    if not asr.model.is_multilingual:
        raise ValueError("expected a multilingual Whisper model")
    source = Path(__file__).resolve().parents[1] / "benchmarks" / "compact-steps.json"
    cases = json.loads(source.read_text(encoding="utf-8"))["cases"]
    results = []
    with TemporaryDirectory() as directory:
        for case in cases:
            paths, rate = synthesize_pair(args, case, Path(directory))
            reference = next(row for row in case["conditions"] if row["steps"] == 8)
            if sha256(paths[0]) != reference["pcm_sha256"]:
                raise ValueError(f"Float PCM changed in {case['id']}")
            audio = [np.fromfile(path, dtype="<f4") for path in paths]
            quality = compare(metrics, asr, *audio, case, rate)
            results.append({
                **{key: case[key] for key in ("id", "language", "voice", "length", "text")},
                "float_pcm_sha256": reference["pcm_sha256"],
                "integer_pcm_sha256": sha256(paths[1]), **quality,
            })
            print(f"{case['id']}: {quality['log_mel_rmse_db_vs_float']:.3f} dB", flush=True)
    wasm = []
    if args.wasm_pcm_dir:
        for target in ("simd", "relaxed"):
            for mode in ("asym", "sym"):
                case = {"id": f"wasm-{target}-{mode}", "language": "uk", "voice": "M1", "text": TEXT}
                paths = [args.wasm_pcm_dir / f"wasm-{target}-{tag}.f32" for tag in ("float", mode)]
                audio = [np.fromfile(path, dtype="<f4") for path in paths]
                wasm.append({
                    **case, "float_pcm_sha256": sha256(paths[0]), "integer_pcm_sha256": sha256(paths[1]),
                    **compare(metrics, asr, *audio, case, 44100),
                })
    mel_errors = [row["log_mel_rmse_db_vs_float"] for row in results]
    report = {
        "schema_version": 1,
        "model_sha256": sha256(args.model),
        "options": {"speed": 1.05, "steps": 8, "seed": 42},
        "quality_protocol": "Same log-mel and Whisper protocol as compact-steps.json.",
        "whisper_model_bin_sha256": sha256(args.whisper_model / "model.bin"),
        "whisper_library": metrics["faster_whisper"].__version__,
        "native_avx2_asym_4t": results,
        "native_summary": {
            "median_log_mel_rmse_db_vs_float": statistics.median(mel_errors),
            "max_log_mel_rmse_db_vs_float": max(mel_errors),
            "input_chars": sum(case["input_chars"] for case in results),
            "float_asr_char_edits": sum(case["float_asr_char_edits"] for case in results),
            "integer_asr_char_edits": sum(case["integer_asr_char_edits"] for case in results),
            "matching_asr_transcripts": sum(case["asr_char_edits_vs_float_transcript"] == 0 for case in results),
        },
        "wasm_control_phrase": wasm,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
