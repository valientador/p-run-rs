"""Run the Windows CPU comparison sequentially and checkpoint each configuration."""
import argparse
import ctypes as ct
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import wave
import winreg

import numpy as np
import onnxruntime

from adapters.onnx_adapter import GRAPH_FILES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = [
    ("01-original-fp32", "Original FP32", "ort", "original", "float"),
    ("02-robbiemed-int8", "robbiemed INT8", "ort", "robbiemed", "float"),
    ("03-tiny-fp32", "P-Run FP32", "p-run", "fp32", "float"),
    ("04-tiny-int8", "P-Run INT8", "p-run", "int8", "float"),
    ("05-tiny-balanced", "P-Run Balanced", "p-run", "balanced", "float"),
    ("06-tiny-compact", "P-Run Compact", "p-run", "compact", "float"),
    ("07-tiny-small", "P-Run Small", "p-run", "small", "float"),
    ("08-tiny-balanced-asym", "P-Run Balanced W4A8 Asym", "p-run", "balanced", "asym"),
    ("09-tiny-compact-asym", "P-Run Compact W4A8 Asym", "p-run", "compact", "asym"),
    ("10-tiny-small-asym", "P-Run Small W4A8 Asym", "p-run", "small", "asym"),
]
RELEASE_MODELS = [MODELS[i] for i in (0, 1, 8, 9)]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def capture(*cmd):
    return subprocess.check_output(cmd, cwd=ROOT, text=True, encoding="utf-8", errors="replace").strip()


def topology():
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    api = kernel.GetLogicalProcessorInformationEx
    api.argtypes = (ct.c_uint32, ct.c_void_p, ct.POINTER(ct.c_uint32))
    size = ct.c_uint32()
    api(0xFFFF, None, ct.byref(size))
    buf = ct.create_string_buffer(size.value)
    if not api(0xFFFF, buf, ct.byref(size)):
        raise ct.WinError(ct.get_last_error())
    records = []
    offset = 0
    while offset < size.value:
        relation, length = struct.unpack_from("<II", buf, offset)
        records.append((relation, buf[offset:offset + length]))
        offset += length
    cores = [struct.unpack_from("<Q", item, 32)[0] for rel, item in records if rel == 0]
    domains = [struct.unpack_from("<Q", item, 40)[0] for rel, item in records
               if rel == 2 and item[8] == 3 and len(item) >= 48]
    kernel.GetCurrentProcess.restype = ct.c_void_p
    active, system = ct.c_size_t(), ct.c_size_t()
    kernel.GetProcessAffinityMask.argtypes = (ct.c_void_p, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t))
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ct.byref(active), ct.byref(system)):
        raise ct.WinError(ct.get_last_error())
    wanted = {1: 0x04, 4: 0x55}
    masks = {}
    for threads, example in wanted.items():
        valid = lambda mask: mask & active.value == mask and all((mask & core).bit_count() <= 1 for core in cores)
        if domains and any(example & domain == example for domain in domains) and valid(example):
            masks[threads] = example
            continue
        for domain in domains or [active.value]:
            candidates = [m & -m for core in cores if (m := core & domain & active.value)]
            if len(candidates) >= threads:
                masks[threads] = sum(candidates[:threads])
                break
        if threads not in masks:
            raise ValueError(f"no verified affinity for {threads} threads")
    return {
        "physical_cores": len(cores), "logical_processors": sum(m.bit_count() for m in cores),
        "core_masks": [hex(m) for m in cores], "l3_domain_masks": [hex(m) for m in domains],
        "affinity": masks,
    }


def environment(exe, revision):
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    bios_mem = ct.c_uint64()
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    if not kernel.GetPhysicallyInstalledSystemMemory(ct.byref(bios_mem)):
        raise ct.WinError(ct.get_last_error())
    return {
        "utc": datetime.now(timezone.utc).isoformat(), "cpu": cpu, **topology(),
        "architecture": platform.machine(), "installed_ram_bytes": bios_mem.value * 1024,
        "os": platform.platform(), "simd": capture(str(exe), "--simd").split(","),
        "rustc": capture("rustc", "--version"), "python": sys.version,
        "numpy": np.__version__, "onnxruntime": onnxruntime.__version__,
        "engine_commit": revision, "native_exe_sha256": file_hash(exe),
        "power_plan": capture("powercfg", "/GETACTIVESCHEME"),
        "providers": ["CPUExecutionProvider"], "ort_execution": "sequential, inter_op=1, ORT_ENABLE_ALL",
    }


def manifest(cfg, exe, models):
    original_hashes = dict(line.split()[::-1] for line in (ROOT / "scripts/supertonic-3.sha256").read_text().splitlines())
    ort_dir = Path(onnxruntime.__file__).parent / "capi"
    ort_artifacts = [p for p in ort_dir.iterdir() if p.suffix.lower() in (".dll", ".pyd")
                     and "onnxruntime" in p.name]

    def installed_bytes(directory, excluded=()):
        return sum(p.stat().st_size for p in directory.rglob("*")
                   if p.is_file() and not set(p.relative_to(directory).parts).intersection(excluded)
                   and p.suffix.lower() not in (".pyc", ".pdb"))

    excluded = ("tests", "test", "__pycache__", "doc", "docs", "include", "site-packages", "ensurepip")
    py_root = Path(sys.base_prefix)
    py_entrypoints = [Path(sys.executable), *py_root.glob("python*.dll"), *py_root.glob("vcruntime*.dll")]
    numpy_root = Path(np.__file__).parent
    ort_support = {
        "cpython": sum(path.stat().st_size for path in set(py_entrypoints))
                   + installed_bytes(py_root / "Lib", excluded) + installed_bytes(py_root / "DLLs", excluded),
        "numpy": installed_bytes(numpy_root, excluded) + installed_bytes(numpy_root.with_name("numpy.libs")),
        "onnxruntime_python": sum(path.stat().st_size for path in ort_dir.parent.rglob("*.py")
                                  if not set(path.relative_to(ort_dir.parent).parts).intersection(excluded)),
    }
    rows = {}
    for key, label, runtime, profile, backend in models:
        if runtime == "ort":
            files = {Path(cfg["original_root"]) / name: digest for name, digest in original_hashes.items()
                     if name.startswith("onnx/") or name == f"voice_styles/{cfg['voice']}.json"}
            if profile == "robbiemed":
                for name, digest in cfg["robbiemed_hashes"].items():
                    del files[Path(cfg["original_root"]) / "onnx" / name]
                    files[Path(cfg["robbiemed_root"]) / name] = digest
            artifacts = ort_artifacts
        else:
            files = {Path(cfg["prk_root"]) / f"supertonic-3-{profile}.prk": cfg["prk_hashes"][profile]}
            artifacts = [exe]
        assets = []
        for path, digest in files.items():
            actual = file_hash(path)
            if actual != digest:
                raise ValueError(f"{path}: expected {digest}, got {actual}")
            assets.append({"file": str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path),
                           "bytes": path.stat().st_size, "sha256": actual})
        runtime_bytes = sum(p.stat().st_size for p in artifacts)
        support_bytes = sum(ort_support.values()) if runtime == "ort" else 0
        model_bytes = sum(a["bytes"] for a in assets)
        rows[key] = dict(label=label, runtime=runtime, profile=profile, backend=backend, files=assets,
                         model_bytes=model_bytes, runtime_bytes=runtime_bytes,
                         runtime_support_bytes=support_bytes,
                         model_plus_runtime_bytes=model_bytes + runtime_bytes + support_bytes,
                         runtime_artifacts=[dict(file=p.name, bytes=p.stat().st_size) for p in artifacts])
    return dict(revisions={k: cfg[k] for k in ("original_revision", "robbiemed_revision", "prk_revision")},
                ort_runtime_support=ort_support, configurations=rows)


def worker(cfg, model, cases, mode, threads, steps, mask, directory, exe):
    key, _, runtime, profile, backend = model
    overrides = dict(cases=cases, mode=mode, steps=steps, threads=threads, affinity=mask, output=str(directory), profile=profile)
    if runtime == "ort":
        request = directory / "job.json"
        save(request, cfg | overrides)
        cmd = [sys.executable, str(HERE / "adapters/onnx_adapter.py"), str(request)]
    else:
        case_file = directory / "cases.tsv"
        case_file.write_text("".join("\t".join(c[k] for k in ("id", "language", "role", "text")) + "\n"
                                     for c in cases), encoding="utf-8")
        cmd = [str(exe), str(Path(cfg["prk_root"]) / f"supertonic-3-{profile}.prk"), backend, mode,
               str(threads), str(steps), str(cfg["speed"]), str(cfg["seed"]), cfg["voice"],
               f"{mask:x}", str(cfg["warmup"]), str(cfg["runs"]), str(cfg["retry_cv"]),
               str(case_file), str(directory)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode:
        raise RuntimeError(f"{key} {mode} {threads}t {steps} steps exited {proc.returncode}:\n{proc.stderr}\n{proc.stdout}")
    return [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]


def write_wav(raw, target, rate):
    pcm = np.fromfile(raw, dtype="<f4")
    if not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError(f"bad PCM in {raw}")
    target.parent.mkdir(parents=True, exist_ok=True)
    scaled = np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2")
    with wave.open(str(target), "wb") as file:
        file.setparams((1, 2, rate, 0, "NONE", ""))
        file.writeframes(scaled.tobytes())
    return dict(pcm_sha256=file_hash(raw), peak=float(np.max(np.abs(pcm))),
                clipping_ratio=float(np.mean(np.abs(pcm) >= 1)), silence_ratio=float(np.mean(np.abs(pcm) < 1e-3)),
                nan_inf=int((~np.isfinite(pcm)).sum()))


def latency(values):
    mean = statistics.mean(values)
    deviation = statistics.stdev(values) if len(values) > 1 else 0
    return dict(n=len(values), median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                mean_ms=mean, stdev_ms=deviation, cv=deviation / mean)


def summary(records, destination):
    rows = []
    for task in records.values():
        for case in task["cases"]:
            if not case["measured"]:
                continue
            stats = latency([r["ms"] for r in case["measured"]])
            duration = case["first"]["samples"] / case["first"]["rate"]
            ttfa = [r["ttfa_ms"] for r in case["measured"] if r["chunks"]]
            rows.append(dict(key=task["key"], phase=task["phase"], model=task["model"], threads=task["threads"],
                             steps=task["steps"], case=case["id"], **stats, duration_s=duration,
                             rtf=stats["median_ms"]/1000/duration, realtime_x=duration*1000/stats["median_ms"],
                             first_ms=case["first"]["ms"], first_request=case["first_request"],
                             model_ms=task["load"]["model_ms"], session_ms=task["load"]["session_ms"],
                             baseline_mib=task["load"]["baseline_bytes"]/2**20,
                             post_load_mib=task["load"]["post_load_bytes"]/2**20,
                             peak_mib=case["peak_bytes"]/2**20,
                             increment_mib=(case["peak_bytes"]-task["load"]["baseline_bytes"])/2**20,
                             ttfa_median_ms=statistics.median(ttfa) if ttfa else None,
                             chunks=case["first"]["chunks"] or None))
    if rows:
        with (destination / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer=csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def input_check(cfg, cases, mask, scratch, exe, profiles, reference):
    outputs = {}
    for model in profiles:
        destination = scratch / model[0]
        destination.mkdir()
        worker(cfg, model, cases, "trace", 1, 1, mask, destination, exe)
        outputs[model[0]] = destination
    rows = []
    base = outputs[reference]
    for model in profiles:
        directory = outputs[model[0]]
        for expected in sorted(base.glob("*-noise.f32")):
            prefix = expected.name.removesuffix("noise.f32")
            noise = directory / expected.name
            ids = directory / (prefix + "text_ids.f32")
            reference_ids = base / ids.name
            duration = float(np.fromfile(directory / (prefix + "duration.f32"), dtype="<f4")[0])
            row = dict(model=model[0], chunk=prefix.rstrip("-"), ids_identical=ids.read_bytes() == reference_ids.read_bytes(),
                       noise_length=noise.stat().st_size // 4, reference_length=expected.stat().st_size // 4,
                       noise_bit_identical=noise.read_bytes() == expected.read_bytes(), predictor_seconds=duration)
            rows.append(row)
    if not rows or not all(row["ids_identical"] for row in rows):
        raise ValueError("ONNX and Rust tokenization differ")
    return rows


def performance(cfg, cases, location, exe, selected, revision):
    env_path = location / "environment.json"
    env = read(env_path) if env_path.exists() else environment(exe, revision)
    if env["engine_commit"] != revision:
        raise ValueError("use a new results directory for a different P-Run revision")
    binary_digest = file_hash(exe)
    if env.get("native_exe_sha256", binary_digest) != binary_digest:
        raise ValueError("use a new results directory for a different native binary")
    if (env.get("benchmark_group", selected) == "release") != (selected == "release"):
        raise ValueError("use a new results directory for the release comparison")
    env.setdefault("benchmark_group", selected or "all")
    save(env_path, env)
    release = selected == "release"
    models = RELEASE_MODELS if release else MODELS
    save(location / "model-manifest.json", manifest(cfg, exe, models))
    raw = location / "raw-results.json"
    records = read(raw) if raw.exists() else {}
    main = [case for case in cases if case["role"] == "main"]
    scratch_base = location / ".scratch"
    scratch_base.mkdir(exist_ok=True)
    masks = {int(k): v for k,v in env["affinity"].items()}
    if not (location / "input-validation.json").exists():
        print("Verifying tokens and initial latent against native traces", flush=True)
        with tempfile.TemporaryDirectory(dir=scratch_base) as scratch:
            validation = input_check(
                cfg, main if release else cases, masks[1], Path(scratch), exe,
                models if release else MODELS[:7],
                "01-original-fp32" if release else "03-tiny-fp32",
            )
        save(location / "input-validation.json", validation)
        print(f"Input validation: {sum(row['noise_bit_identical'] for row in validation)}/{len(validation)} exact latents", flush=True)
    stages = []
    for threads in cfg["threads"]:
        order = models if threads == 1 else list(reversed(models))
        corpus = cases if threads == 4 and not release else main
        stages.extend(("main", item, threads, 8, corpus) for item in order)
    if not release:
        for threads in cfg["threads"]:
            order = RELEASE_MODELS if threads == 1 else list(reversed(RELEASE_MODELS))
            stages.extend(("low", item, threads, 5, main[:1]) for item in order)
        for steps in (5,8):
            order = [(model, mode) for model in (MODELS[8],MODELS[9]) for mode in ("batch","stream")]
            stages.extend((f"stream-{mode}", item, 4, steps, main[2:]) for item,mode in order)
    for phase, model, threads, steps, dataset in stages:
        if selected and not release and phase != selected:
            continue
        mode = "stream" if phase == "stream-stream" else "batch"
        key = f"{phase}-{model[0]}-{threads}t-{steps}s"
        if key in records:
            print(f"skip {key}", flush=True)
            continue
        print(f"run {key}", flush=True)
        with tempfile.TemporaryDirectory(dir=scratch_base) as scratch:
            directory=Path(scratch)
            load, *raw_runs = worker(cfg, model, dataset, mode, threads, steps, masks[threads], directory, exe)
            results = []
            for i, case in enumerate(dataset):
                runs = [row for row in raw_runs if row["case"]==case["id"]]
                if not runs or any(r["rate"] != 44100 or r["samples"] <= 0 for r in runs):
                    raise ValueError(f"{key}/{case['id']}: incomplete or invalid audio")
                stress = case["role"] == "stress"
                measured = [] if stress else runs[1+cfg["warmup"]:]
                if not stress and len(measured) not in (cfg["runs"], 2*cfg["runs"]):
                    raise ValueError(f"{key}/{case['id']}: unexpected run count")
                info = {}
                if mode == "batch":
                    target = Path("audio") / key / f"{case['id']}.wav"
                    info = write_wav(directory / f"{case['id']}.f32", location / target, runs[0]["rate"])
                    info["wav"] = target.as_posix()
                results.append(dict(id=case["id"], first=runs[0], first_request=(i == 0),
                                    warmups=[] if stress else runs[1:1+cfg["warmup"]], measured=measured,
                                    peak_bytes=max(r["peak_bytes"] for r in runs), **info))
            records[key] = dict(key=key, phase=phase, model=model[0], threads=threads, steps=steps,
                                affinity=hex(masks[threads]), load=load, cases=results)
            save(raw, records)
            summary(records, location)
        primary = [f"{case['id']}={latency([v['ms'] for v in case['measured']])['median_ms']:.0f} ms"
                   for case in results if case["measured"]]
        print(f"saved {key}: {', '.join(primary)}", flush=True)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / ".local" / "comparative-v1")
    parser.add_argument("--phase", choices=("all","performance","quality","report"), default="all")
    parser.add_argument("--group", choices=("main","low","stream-batch","stream-stream","release"))
    parser.add_argument("--asr-device", choices=("auto","cpu","cuda"), default="auto")
    parser.add_argument("--reuse-quality-from", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--native-revision", help="Git revision used to build a supplied --native binary")
    args=parser.parse_args()
    if args.native_revision and args.native is None:
        parser.error("--native-revision requires --native")
    if args.native is not None and not args.native.is_file():
        parser.error("--native must point to an existing executable")
    cfg=read(HERE / "config.json")
    for name in ("original_root","robbiemed_root","prk_root","asr_model"):
        cfg[name]=str(ROOT / cfg[name])
    cases=read(HERE / "dataset.json")
    output=args.results.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all","performance"):
        native = args.native or ROOT / "target/release/examples/comparative_bench.exe"
        if not native.is_file():
            subprocess.run(["cargo","build","--release","--example","comparative_bench"], cwd=ROOT, check=True)
        revision = capture("git", "rev-parse", "--verify", (args.native_revision or "HEAD") + "^{commit}")
        records=performance(cfg,cases,output,native.resolve(),args.group,revision)
    else:
        records=read(output / "raw-results.json")
    if args.phase in ("all","quality"):
        from quality import evaluate
        evaluate(cfg,cases,records,output,args.asr_device,args.reuse_quality_from)
    if args.phase in ("all","quality","report"):
        from report import render
        render(cfg,cases,summary(records,output),output)


if __name__ == "__main__":
    main()
