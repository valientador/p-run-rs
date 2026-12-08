"""Measure denoising steps on a fixed multilingual, two-voice compact corpus."""

import argparse
import itertools
import json
import os
import platform
from pathlib import Path

from benchmark import RUNS, WARMUP, collect, sha256, stats

STEPS = (3, 4, 5, 6, 8)
TEXTS = {
    "uk": (
        "Доброго ранку!",
        "Привіт, світе! Сьогодні чудовий день.",
    ),
    "en": (
        "Good morning!",
        "A gentle breeze moved through the open window.",
    ),
    "ko": (
        "좋은 아침이에요!",
        "오늘 아침에는 날씨가 좋아서 친구와 함께 공원을 걸었어요.",
    ),
    "ja": (
        "おはようございます。",
        "明日の朝、駅で友達と会って、一緒に公園まで歩きます。",
    ),
}
VOICES = ("M1", "F1")


def corpus():
    for lang, voice, length in itertools.product(TEXTS, VOICES, ("short", "long")):
        text = TEXTS[lang][length == "long"]
        yield {"id": f"{lang}-{voice}-{length}", "language": lang,
               "voice": voice, "length": length, "text": text}


def save_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def measure(args, case, steps):
    pcm = args.pcm_dir / f'{case["id"]}-{steps}.f32'
    report = collect([
        args.native.resolve(), args.model, case["language"], case["voice"], str(args.threads),
        str(WARMUP), str(RUNS), case["text"], pcm, str(steps),
    ])
    if len(report["repeat"]) != RUNS or "profile" in report["first"]:
        raise ValueError("expected an uninstrumented benchmark binary and 20 repeat samples")
    samples_ms = [row["ms"] for row in report["repeat"]]
    resident = [row["peak_working_set_bytes"] for row in report["repeat"]
                if row["peak_working_set_bytes"] is not None]
    sample_rate, samples = report["sample_rate"], report["samples"]
    if not samples or sample_rate != 44100 or pcm.stat().st_size != samples * 4:
        raise ValueError(f"invalid result for {case['id']} at {steps} steps")
    duration_ms = samples / sample_rate * 1000
    return {
        "steps": steps,
        "sample_rate": sample_rate,
        "samples": samples,
        "pcm_file": pcm.name,
        "pcm_sha256": sha256(pcm),
        "load_ms": report["load"]["ms"],
        "first_ms": report["first"]["ms"],
        "first_rtf": report["first"]["ms"] / duration_ms,
        "repeat_ms": stats(samples_ms),
        "repeat_rtf": stats([value / duration_ms for value in samples_ms]),
        "repeat_samples_ms": samples_ms,
        "max_peak_working_set_bytes": max(resident, default=None),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--pcm-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--affinity", help="Windows affinity mask in hexadecimal without a prefix")
    ap.add_argument("--cpu", default=platform.processor())
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.pcm_dir.mkdir(parents=True, exist_ok=True)
    for key in ("PRUN_BENCH_AFFINITY", "PRUN_BENCH_PAUSE_MS", "PRUN_BENCH_CPU_TIME",
                "PRUN_BENCH_ALTERNATE_PROFILE"):
        os.environ.pop(key, None)
    if args.affinity:
        if platform.system() != "Windows":
            ap.error("--affinity applies to Windows only")
        os.environ["PRUN_BENCH_AFFINITY"] = args.affinity
    metadata = {
        "schema_version": 1,
        "steps": list(STEPS),
        "os": platform.platform(),
        "cpu": args.cpu,
        "threads": args.threads,
        "windows_affinity_hex": args.affinity,
        "runs_per_condition": RUNS,
        "extra_warmups_before_repeat": WARMUP,
        "p95_method": "nearest rank",
        "model": {"bytes": args.model.stat().st_size, "sha256": sha256(args.model)},
        "benchmark_binary_sha256": sha256(args.native),
        "options": {"seed": 42, "speed": 1.05},
    }
    report = {**metadata, "cases": []}
    if args.resume and args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if any(report.get(key) != value for key, value in metadata.items()):
            raise ValueError("existing report was measured with different settings")
    completed = {row["id"]: row for row in report["cases"]}
    for i, case in enumerate(corpus()):
        entry = completed.get(case["id"])
        if entry is None:
            entry = {**case, "conditions": []}
            report["cases"].append(entry)
        elif any(entry.get(key) != value for key, value in case.items()):
            raise ValueError(f"the corpus changed for {case['id']}")
        ready = {row["steps"]: row for row in entry["conditions"]}
        rotation = i % len(STEPS)
        for steps in STEPS[rotation:] + STEPS[:rotation]:
            if steps in ready:
                pcm = args.pcm_dir / ready[steps]["pcm_file"]
                if sha256(pcm) != ready[steps]["pcm_sha256"]:
                    raise ValueError(f"saved PCM differs for {case['id']} at {steps} steps")
                continue
            row = measure(args, case, steps)
            entry["conditions"].append(row)
            entry["conditions"].sort(key=lambda row: row["steps"])
            save_json(args.output, report)
            print(f"{case['id']}, {steps} steps, {row['repeat_ms']['median']:.1f} ms",
                  flush=True)


if __name__ == "__main__":
    main()
