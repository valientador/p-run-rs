"""Compare fresh runtimes with persistent sessions and check 100-request stability."""

import argparse
import json
import os
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark import RUNS, TEXT, WARMUP, sha256, stats

STABILITY_RUNS = 100
TARGETS = (("native-1", 1), ("native-4", 4), ("simd128", 1), ("relaxed-simd", 1))


def run(args, target, threads, mode, pcm, runs, heap=False):
    persistent = mode == "session"
    directory = args.candidate_dir if persistent else args.reference_dir
    env = dict(os.environ)
    for key in ("AFFINITY", "PAUSE_MS", "CPU_TIME", "ALTERNATE_PROFILE", "HEAP", "SESSION", "INTEGER"):
        env.pop(f"PRUN_BENCH_{key}", None)
    mark = "-heap" if heap else ""
    if target.startswith("native"):
        exe = directory / f"native{mark}{'.exe' if os.name == 'nt' else ''}"
        affinity = args.affinity_1 if threads == 1 else args.affinity_4
        if affinity:
            env["PRUN_BENCH_AFFINITY"] = affinity
        if persistent:
            env["PRUN_BENCH_SESSION"] = "1"
        if heap:
            env["PRUN_BENCH_HEAP"] = "1"
        command = [exe.resolve(), args.model, "uk", "M1", str(threads),
                   str(WARMUP), str(runs), TEXT, pcm]
    else:
        command = [args.node, "--expose-gc", Path(__file__).with_name("benchmark-wasm.mjs"),
                   directory / f"{target}{mark}.wasm", args.model, str(WARMUP),
                   str(runs), TEXT, pcm, "--single-instance"]
        if persistent:
            command.append("--session")
        if heap:
            command.append("--heap")
    report = json.loads(subprocess.check_output(command, env=env, encoding="utf-8"))
    if len(report["repeat"]) != runs:
        raise ValueError(f"incomplete benchmark for {target} {mode}")
    report["pcm_sha256"] = sha256(pcm)
    return report


def timings(reports, target):
    rows = [row for report in reports for row in report["repeat"]]
    memory_key = "peak_working_set_bytes" if target.startswith("native") else "linear_memory_bytes"
    duration_ms = reports[0]["samples"] * 1000 / reports[0]["sample_rate"]
    values = [row["ms"] for row in rows]
    peaks = [row[memory_key] for row in rows if row[memory_key] is not None]
    loads = [report["load"] for report in reports]
    if not target.startswith("native"):
        loads = [report["load"][0] for report in reports]
    first = [report["first"] if target.startswith("native") else report["first"][0] for report in reports]
    return {
        "load_samples_ms": [row["ms"] for row in loads],
        "session_create_samples_ms": [report.get("session_create_ms", 0) for report in reports],
        "first_samples_ms": [row["ms"] for row in first],
        "repeat_ms": stats(values),
        "repeat_rtf": stats([v / duration_ms for v in values]),
        "repeat_samples_ms": values,
        "memory_metric": memory_key,
        "repeat_memory_bytes": [row[memory_key] for row in rows],
        "max_memory_bytes": max(peaks, default=None),
    }


def heap_measurements(report):
    samples = [row["heap"] if "heap" in row else row["profile"]["total"] for row in report["repeat"]]
    result = {
        "allocations": stats([sample["allocations"] for sample in samples]),
        "reallocations": stats([sample["reallocations"] for sample in samples]),
        "allocation_events": stats([sample["allocations"] + sample["reallocations"] for sample in samples]),
        "requested_bytes": stats([sample["requested_bytes"] for sample in samples]),
        "max_heap_peak_bytes": max(sample["heap_peak_bytes"] for sample in samples),
        "samples": samples,
    }
    if "live_bytes" in samples[0]:
        live = [sample["live_bytes"] for sample in samples]
        result["live_heap_range_bytes"] = [min(live), max(live)]
    return result


def validate_pcm(row, expected):
    if row["pcm_sha256"] != expected or (row["samples"], row["sample_rate"]) != (173262, 44100):
        raise ValueError("persistent and reference PCM differ")


def test_target(args, target, threads, temp):
    print(f"{target} release timings", flush=True)
    pairs = {"reference": [], "session": []}
    size = 5 if target.startswith("native") else RUNS
    for i in range(RUNS // size):
        order = ("reference", "session") if i % 2 == 0 else ("session", "reference")
        for mode in order:
            pcm = temp / f"{target}-{mode}.f32"
            pairs[mode].append(run(args, target, threads, mode, pcm, size))
    expected = pairs["reference"][0]["pcm_sha256"]
    for rows in pairs.values():
        for row in rows:
            validate_pcm(row, expected)
    result = {"target": target, "threads": threads, "pcm_sha256": expected, "pcm_bitwise_equal": True}
    for mode, reports in pairs.items():
        result[mode] = {"release": timings(reports, target)}
    if "engine" in pairs["reference"][0]:
        result["engine"] = pairs["reference"][0]["engine"]
    return result


def test_heap(args, result, temp):
    target, threads, expected = result["target"], result["threads"], result["pcm_sha256"]
    print(f"{target} allocation and stability checks", flush=True)
    reference = run(args, target, threads, "reference", temp / f"{target}-ref-heap.f32", RUNS, heap=True)
    validate_pcm(reference, expected)
    candidate = run(args, target, threads, "session", temp / f"{target}-session-heap.f32", STABILITY_RUNS, heap=True)
    validate_pcm(candidate, expected)
    stable = heap_measurements(candidate)
    key = result["session"]["release"]["memory_metric"]
    peaks = [row[key] for row in candidate["repeat"] if row[key] is not None]
    return {
        "reference": heap_measurements(reference),
        "session": heap_measurements({**candidate, "repeat": candidate["repeat"][:RUNS]}),
        "stability": {
            "runs": STABILITY_RUNS, "pcm_identical_on_every_request": True,
            "max_allocation_events": max(row["allocations"] + row["reallocations"] for row in stable["samples"]),
            "max_memory_bytes": max(peaks, default=None),
            "first_to_last_memory_bytes": [peaks[0], peaks[-1]] if peaks else None,
            "heap": stable,
        },
    }


def test_wasm_pair(args, row, temp):
    target = row["target"]
    print(f"{target} interleaved release timings", flush=True)
    pcm = temp / f"{target}-interleaved.f32"
    command = [
        args.node, "--expose-gc", Path(__file__).with_name("benchmark-wasm.mjs"),
        args.candidate_dir / f"{target}.wasm", args.model, str(WARMUP), str(RUNS), TEXT, pcm,
        "--session", "--paired-reference", args.reference_dir / f"{target}.wasm",
    ]
    result = json.loads(subprocess.check_output(command, encoding="utf-8"))
    for value in result.values():
        validate_pcm(value, row["pcm_sha256"])
        if len(value["repeat"]) != RUNS:
            raise ValueError("incomplete interleaved WASM benchmark")
    return {mode: timings([value], target) for mode, value in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--cpu", default=platform.processor())
    parser.add_argument("--affinity-1")
    parser.add_argument("--affinity-4")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--paired-wasm", action="store_true")
    args = parser.parse_args()
    metadata = {
        "schema_version": 1, "cpu": args.cpu, "os": platform.platform(),
        "model": {"bytes": args.model.stat().st_size, "sha256": sha256(args.model)},
        "input": {"text": TEXT, "language": "uk", "voice": "M1", "steps": 8, "speed": 1.05, "seed": 42},
        "warmed_runs": RUNS, "extra_warmups": WARMUP, "p95_method": "nearest rank",
        "affinity_masks_hex": {"native-1": args.affinity_1, "native-4": args.affinity_4},
        "stability_profilers_run_concurrently": True,
    }
    report = {**metadata, "targets": []}
    if args.resume and args.output.is_file():
        saved = json.loads(args.output.read_text(encoding="utf-8"))
        if any(saved.get(key) != value for key, value in metadata.items()):
            raise ValueError("existing report was measured with different settings")
        report = saved

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)

    with TemporaryDirectory() as directory:
        temp = Path(directory)
        completed = {row["target"] for row in report["targets"]}
        for target, threads in TARGETS:
            if target not in completed:
                report["targets"].append(test_target(args, target, threads, temp))
                save()
        if args.paired_wasm:
            for row in report["targets"]:
                if not row["target"].startswith("native") and "interleaved_release" not in row:
                    row["interleaved_release"] = test_wasm_pair(args, row, temp)
                    save()
        with ThreadPoolExecutor(max_workers=len(TARGETS)) as workers:
            checks = {workers.submit(test_heap, args, row, temp): row for row in report["targets"]
                      if "heap_checks" not in row}
            for finished in as_completed(checks):
                checks[finished]["heap_checks"] = finished.result()
                save()


if __name__ == "__main__":
    main()
