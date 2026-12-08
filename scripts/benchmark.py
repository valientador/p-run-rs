"""Capture the reference phrase on native P-Run and optional Node WASM builds."""

import argparse
import array
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

TEXT = "Привіт, світе! Сьогодні чудовий день."
RUNS = 20
WARMUP = 2
GRAPHS = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]


def stats(values):
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def stages(load, first, repeat, memory_key):
    result = {}
    for label, rows in {"load": load, "first": first, "repeat": repeat}.items():
        memory = [row[memory_key] for row in rows if row[memory_key] is not None]
        elapsed = [row["ms"] for row in rows]
        result[label] = {
            "ms": stats(elapsed),
            "samples_ms": elapsed,
            f"max_{memory_key}": max(memory, default=None),
        }
    return result


def collect(command):
    return json.loads(subprocess.check_output(command, encoding="utf-8"))


def summarize_metrics(metrics):
    result = {
        field: stats([item[field] for item in metrics])
        for field in ("ms", "share_pct", "allocations", "reallocations")
    }
    for field in ("heap_peak_bytes", "heap_peak_growth_bytes"):
        result[f"max_{field}"] = max(item[field] for item in metrics)
    result["calls"] = constant(item["calls"] for item in metrics)
    return result


def constant(values):
    first, *rest = values
    if any(value != first for value in rest):
        raise ValueError(f"expected a fixed workload, got {first!r} and {rest!r}")
    return first


def summarize_profiles(profiles):
    result = {
        "runs": len(profiles),
        "total": summarize_metrics([profile["total"] for profile in profiles]),
        "graphs": [],
    }
    for graphs in zip(*(profile["graphs"] for profile in profiles), strict=True):
        entry = {
            "name": constant(graph["name"] for graph in graphs),
            "metrics": summarize_metrics([graph["metrics"] for graph in graphs]),
            "nodes": [],
        }
        for nodes in zip(*(graph["nodes"] for graph in graphs), strict=True):
            metadata = constant(
                {key: value for key, value in node.items() if key != "metrics"}
                for node in nodes
            )
            if metadata["cache_skips"] + nodes[0]["metrics"]["calls"] != entry["metrics"]["calls"]:
                raise ValueError("node executions and cache skips do not account for all graph runs")
            entry["nodes"].append(
                {**metadata, "metrics": summarize_metrics([node["metrics"] for node in nodes])}
            )
        result["graphs"].append(entry)
    if [graph["name"] for graph in result["graphs"]] != GRAPHS:
        raise ValueError("incomplete graph profile")
    return result


def capture_native(args, threads, temp):
    print(f"Native, {threads} thread(s)", flush=True)
    plain_pcm = temp / f"native-{threads}.f32"
    profiled_pcm = temp / f"profiled-{threads}.f32"

    def run(binary, warmup=0, repeats=0, pcm="-"):
        return collect([
            binary, args.model, "uk", "M1", str(threads),
            str(warmup), str(repeats), TEXT, pcm,
        ])

    cases = {"candidate": (args.native, plain_pcm)}
    if args.reference_native:
        cases["reference"] = (args.reference_native, temp / f"reference-{threads}.f32")
    cold = {case: [] for case in cases}
    repeat = {case: [] for case in cases}
    block = RUNS if len(cases) == 1 else 5
    for binary, _ in cases.values():
        run(binary)
    for i in range(RUNS):
        order = list(cases)
        if (i + i // (RUNS // block)) % 2:
            order.reverse()
        for case in order:
            binary, pcm = cases[case]
            if i < RUNS // block:
                row = run(binary, WARMUP, block, pcm if i == 0 else "-")
                repeat[case].extend(row["repeat"])
            else:
                row = run(binary)
            cold[case].append(row)
    warm = cold["candidate"][0]

    def run_profiles(binary, pcm):
        first, *rest = [run(binary, WARMUP, block, pcm if i == 0 else "-")
                        for i in range(RUNS // block)]
        first["repeat"].extend(row for part in rest for row in part["repeat"])
        return first

    def latency(case):
        result = stages(
            [row["load"] for row in cold[case]],
            [row["first"] for row in cold[case]],
            repeat[case],
            "peak_working_set_bytes",
        )
        duration_ms = warm["samples"] / warm["sample_rate"] * 1000
        for phase in ("first", "repeat"):
            result[phase]["rtf"] = {
                key: value / duration_ms for key, value in result[phase]["ms"].items()
            }
        return result

    def overhead(case, instrumented):
        profiled_ms = stats([row["ms"] for row in instrumented["repeat"]])
        plain_ms = stats([row["ms"] for row in repeat[case]])
        return {
            "profiled_ms": profiled_ms,
            "overhead_pct": {p: 100 * (profiled_ms[p] / plain_ms[p] - 1) for p in plain_ms},
        }

    profiled = run_profiles(args.profile, profiled_pcm)
    if plain_pcm.read_bytes() != profiled_pcm.read_bytes():
        raise ValueError(f"enabling the profiler changed PCM at {threads} thread(s)")
    constant((row["sample_rate"], row["samples"])
             for samples in cold.values() for row in [*samples, profiled])
    result = {
        "threads": threads,
        "sample_rate": warm["sample_rate"],
        "samples": warm["samples"],
        "pcm_sha256": sha256(plain_pcm),
        "profiled_pcm_bitwise_equal": True,
        "latency": latency("candidate"),
        "profiled": {
            "load": profiled["load"]["profile"],
            "first": profiled["first"]["profile"]["total"],
            "repeat": summarize_profiles([row["profile"] for row in profiled["repeat"]]),
            "instrumentation": overhead("candidate", profiled),
        },
    }
    if args.reference_native:
        _, reference_pcm = cases["reference"]
        result["reference"] = {
            "latency": latency("reference"),
            "pcm_sha256": sha256(reference_pcm),
        }
        result["pcm_vs_reference"] = compare_pcm(reference_pcm, plain_pcm)
        result["vs_reference_pct"] = {
            phase: {
                key: 100 * (value / result["reference"]["latency"][phase]["ms"][key] - 1)
                for key, value in measurement["ms"].items()
            }
            for phase, measurement in result["latency"].items()
        }
        if args.reference_profile:
            reference_capture = run_profiles(args.reference_profile, profiled_pcm)
            if reference_pcm.read_bytes() != profiled_pcm.read_bytes():
                raise ValueError(f"enabling the reference profiler changed PCM at {threads} thread(s)")
            result["reference"]["instrumentation"] = overhead("reference", reference_capture)
            result["reference"]["profiled_repeat_total"] = summarize_metrics(
                [row["profile"]["total"] for row in reference_capture["repeat"]])
    return result, plain_pcm


def compare_pcm(reference, candidate):
    a = array.array("f", reference.read_bytes())
    b = array.array("f", candidate.read_bytes())
    if sys.byteorder != "little":
        a.byteswap()
        b.byteswap()
    diff2 = []
    max_abs = 0
    for expected, actual in zip(a, b, strict=True):
        error = abs(expected - actual)
        max_abs = max(max_abs, error)
        diff2.append(error * error)
    return {
        "bitwise_equal": sha256(reference) == sha256(candidate),
        "max_abs": max_abs,
        "relative_rmse": math.sqrt(math.fsum(diff2) / math.fsum(x * x for x in a)),
    }


def capture_wasm(args, variant, binary, reference, temp):
    print(f"Node WASM, {variant}", flush=True)
    pcm = temp / f"{variant}.f32"
    report = collect([
        args.node, "--expose-gc", Path(__file__).with_name("benchmark-wasm.mjs"),
        binary, args.model, str(WARMUP), str(RUNS), TEXT, pcm,
    ])
    return {
        "variant": variant,
        "threads": 1,
        "engine": report["engine"],
        "sample_rate": report["sample_rate"],
        "samples": report["samples"],
        "pcm_sha256": sha256(pcm),
        "pcm_vs_native_1_thread": compare_pcm(reference, pcm),
        "wasm_compile_ms": report["compile_ms"],
        "wasm_instantiate_ms": stats(report["instantiate_ms"]),
        "latency": stages(report["load"], report["first"], report["repeat"], "linear_memory_bytes"),
    }


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--reference-native", type=Path)
    parser.add_argument("--reference-profile", type=Path)
    parser.add_argument("--simd128", type=Path)
    parser.add_argument("--relaxed-simd", type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--rustc", default="rustc")
    parser.add_argument("--cpu", default=platform.processor())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.reference_profile and not args.reference_native:
        parser.error("--reference-profile requires --reference-native")
    result = {
        "schema_version": 1,
        "os": platform.platform(),
        "cpu": args.cpu,
        "rustc": subprocess.check_output([args.rustc, "--version"], text=True).strip(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model": {"bytes": args.model.stat().st_size, "sha256": sha256(args.model)},
        "input": {"text": TEXT, "language": "uk", "voice": "M1", "steps": 8, "speed": 1.05, "seed": 42},
        "runs_per_latency_phase": RUNS,
        "extra_warmups_before_repeat": WARMUP,
        "p95_method": "nearest rank",
        "native_repeat_samples_per_process": 5 if args.reference_native else RUNS,
        "native": [],
        "wasm": [],
    }

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        single, reference = capture_native(args, 1, temp)
        result["native"].append(single)
        save()
        four, pcm = capture_native(args, 4, temp)
        four["pcm_bitwise_equal_to_one_thread"] = pcm.read_bytes() == reference.read_bytes()
        result["native"].append(four)
        save()
        for variant, binary in (("simd128", args.simd128), ("relaxed-simd", args.relaxed_simd)):
            if binary:
                result["wasm"].append(capture_wasm(args, variant, binary, reference, temp))
                save()


if __name__ == "__main__":
    main()
