"""Local ASR, timing-independent quality measurements and aligned log-mel distance."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
import wave

import numpy as np

from run_benchmark import ROOT, file_hash, read, save

DLL_HANDLES = []


def configure_cuda():
    directories = [p for p in (ROOT / ".local/comparative-cuda").glob("nvidia/*/bin") if p.is_dir()]
    for path in directories:
        DLL_HANDLES.append(os.add_dll_directory(str(path)))
    if directories:
        os.environ["PATH"] = os.pathsep.join([*(str(p) for p in directories), os.environ["PATH"]])


def words(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'").replace("ʼ", "'")
    text = re.sub(r"(?<=\w)'(?=\w)", "", text)
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


def edits(expected, actual):
    # One minimal alignment, with matching words preferred at a tie.
    n, m = len(expected), len(actual)
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    scores[0] = list(range(m + 1))
    for i, word in enumerate(expected, start=1):
        scores[i][0] = i
        for j, decoded in enumerate(actual, start=1):
            scores[i][j] = min(scores[i-1][j-1] + (word != decoded), scores[i-1][j] + 1, scores[i][j-1] + 1)
    omitted, inserted, replaced = [], [], []
    i, j = n, m
    while i or j:
        if i and j and scores[i][j] == scores[i-1][j-1] + (expected[i-1] != actual[j-1]):
            if expected[i-1] != actual[j-1]:
                replaced.append([expected[i-1], actual[j-1]])
            i, j = i-1, j-1
        elif i and scores[i][j] == 1+scores[i-1][j]:
            omitted.append(expected[i-1])
            i -= 1
        else:
            inserted.append(actual[j-1])
            j -= 1
    repeated = [x for x, y in zip(actual, actual[1:]) if x == y]
    return scores[n][m], omitted[::-1], inserted[::-1], replaced[::-1], repeated


def speech_tools():
    # Reuse the project's established resampling, ASR decoding and 64-band filters.
    sys.path.insert(0, str(ROOT / "scripts"))
    src = ROOT / "scripts/evaluate-step-audio.py"
    spec = importlib.util.spec_from_file_location("step_audio", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_audio(name):
    with wave.open(str(name), "rb") as file:
        if file.getnchannels() != 1 or file.getsampwidth() != 2:
            raise ValueError(f"expected mono PCM16 WAV: {name}")
        rate = file.getframerate()
        pcm = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float32) / 32767
    return pcm, rate


def warp(reference, candidate):
    """Return a monotone local alignment using coarse log-mel and a relative time band."""
    def feature(mel):
        coarse = mel[::4].reshape(-1, 8, 8).mean(axis=-1)
        # Suppress absolute level in path selection. The distance itself keeps level errors.
        return coarse - coarse.mean(axis=1, keepdims=True)

    r, c = feature(reference), feature(candidate)
    n, m = len(r), len(c)
    penalty = 6.0
    band = max(8, int(m * 0.18))
    scores = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), dtype=np.uint8)
    scores[0, 0] = 0
    for i in range(1, n + 1):
        center = round(i * m / n)
        lo, hi = max(1, center-band), min(m, center+band)
        cost = np.mean((c[lo-1:hi] - r[i-1]) ** 2, axis=1)
        for j, local_cost in enumerate(cost, start=lo):
            diagonal = scores[i-1, j-1]
            up = scores[i-1, j] + penalty
            left = scores[i, j-1] + penalty
            if diagonal <= up and diagonal <= left:
                scores[i, j] = local_cost + diagonal
            elif up <= left:
                scores[i, j], steps[i, j] = local_cost + up, 1
            else:
                scores[i, j], steps[i, j] = local_cost + left, 2
    if not np.isfinite(scores[n, m]):
        raise ValueError("no alignment path")
    aligned_r, aligned_c = [], []
    i, j = n, m
    while i and j:
        aligned_r.append(i-1)
        aligned_c.append(j-1)
        step = steps[i, j]
        if step != 2:
            i -= 1
        if step != 1:
            j -= 1
    # Turn each reference-frame match into one fractional candidate location.
    ref_ids = np.asarray(aligned_r)
    cand_ids = np.asarray(aligned_c)
    sums = np.bincount(ref_ids, weights=cand_ids, minlength=n)
    counts = np.maximum(1, np.bincount(ref_ids, minlength=n))
    axis = np.arange(len(reference))
    target = np.interp(axis, np.arange(n) * 4, (sums/counts) * 4)
    left = np.minimum(np.floor(target).astype(int), len(candidate)-1)
    right = np.minimum(left+1, len(candidate)-1)
    frac = (target-left)[:, None]
    return candidate[left] * (1-frac) + candidate[right] * frac


def log_mel_distance(ref, other):
    floor = max(float(ref.max()) * 1e-6, 1e-16)
    active = ref.sum(axis=1) >= ref.sum(axis=1).max() * 1e-4
    a = 10 * np.log10(np.maximum(ref, floor))
    b = 10 * np.log10(np.maximum(other, floor))
    aligned = warp(a, b)
    diff = aligned[active] - a[active]
    return dict(rmse_db=float(np.sqrt(np.mean(diff**2))), mae_db=float(np.mean(np.abs(diff))))


def open_asr(model_path, device):
    configure_cuda()
    from faster_whisper import WhisperModel
    precision = "float16" if device == "cuda" else "int8"
    model = WhisperModel(str(model_path), device=device, compute_type=precision, cpu_threads=4,
                         local_files_only=True)
    if not model.model.is_multilingual:
        raise ValueError("expected a multilingual ASR model")
    return model, precision


def probe(path, wav, language):
    tools = speech_tools()
    model, _ = open_asr(path, "cuda")
    pcm, rate = read_audio(wav)
    print(tools.transcribe(model, pcm, rate, language))


def reusable_quality(cfg, case_by_id, items, root, source):
    """Reuse transcripts only when the actual WAV and the input text match."""
    previous = read(source / "quality.json")
    asr = previous["asr"]
    if asr["sha256"] != cfg["asr_model_sha256"] or asr["beam_size"] != 5 or asr["temperature"] != 0:
        raise ValueError("reuse source used a different ASR protocol")
    unchanged = {}
    for _, case in items:
        clip = case["wav"]
        old = previous["clips"].get(clip)
        meta = case_by_id[case["id"]]
        source_wav = source / clip
        if (old and old["language"] == meta["language"] and old["text_raw"] == meta["text"]
                and source_wav.is_file() and file_hash(source_wav) == file_hash(root / clip)):
            unchanged[clip] = (case, old)

    transcripts = {}
    rows = {}
    for clip, (case, old) in unchanged.items():
        transcripts[(case["pcm_sha256"], old["language"])] = old["transcript_raw"]
        if all(ref["reference_wav"] in unchanged for ref in old["log_mel"].values()):
            # The spectral inputs are the WAVs, while these values come from the new raw PCM.
            rows[clip] = old | {key: case[key] for key in (
                "pcm_sha256", "peak", "clipping_ratio", "silence_ratio", "nan_inf"
            )}
    reuse = {"wav_files": len(items), "byte_identical_wav": len(unchanged),
             "reused_quality_rows": len(rows)}
    return asr, reuse, rows, transcripts


def evaluate(cfg, cases, records, root, device, reuse_from=None):
    case_by_id = {c["id"]: c for c in cases}
    items = [(task, case) for task in records.values() for case in task["cases"] if "wav" in case]
    env_path = root / "environment.json"
    env = read(env_path)
    results_path = root / "quality.json"
    results = {}
    transcripts = {}
    reused_asr = None
    if reuse_from is not None:
        reused_asr, reuse, results, transcripts = reusable_quality(cfg, case_by_id, items, root, reuse_from)
        env["wav_reuse"] = reuse
        print(f"WAV verification: {reuse['byte_identical_wav']}/{len(items)} byte-identical, "
              f"{len(results)} complete quality rows reused", flush=True)
        if len(results) == len(items):
            env["asr"] = reused_asr
            reuse["new_asr_passes"] = 0
            save(env_path, env)
            save(results_path, {"asr": reused_asr, "clips": results})
            return results
        device = reused_asr["device"]

    import ctranslate2
    import faster_whisper

    model_path = Path(cfg["asr_model"])
    model_sha = file_hash(model_path / "model.bin")
    if model_sha != cfg["asr_model_sha256"]:
        raise ValueError("ASR weights do not match pinned large-v3")
    first = items[0][1]
    fallback = None
    if device == "auto":
        check = subprocess.run(
            [sys.executable, str(__file__), "--probe", str(model_path), str(root/first["wav"]),
             case_by_id[first["id"]]["language"]], capture_output=True,
            text=True, encoding="utf-8", errors="replace",
        )
        device = "cuda" if check.returncode == 0 else "cpu"
        if check.returncode:
            fallback = (check.stderr.strip().splitlines() or [f"probe exited {check.returncode}"])[-1]
    tools = speech_tools()
    model, precision = open_asr(model_path, device)
    asr = dict(model="large-v3", repository=cfg["asr_repository"], revision=cfg["asr_revision"],
               sha256=model_sha, device=device, compute_type=precision, fallback=fallback,
               faster_whisper=faster_whisper.__version__, ctranslate2=ctranslate2.__version__,
               beam_size=5, temperature=0, language="known for each text")
    if device == "cuda":
        asr["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True,
        ).strip()
    if reused_asr and any(reused_asr.get(key) != asr[key] for key in (
        "sha256", "device", "compute_type", "faster_whisper", "ctranslate2"
    )):
        raise ValueError("changed WAVs require the same ASR runtime as the reused transcripts")
    env["asr"] = asr
    save(env_path, env)
    previous = read(results_path) if results_path.exists() else {}
    if previous and any(previous["asr"].get(key) != asr[key] for key in ("model","sha256","device","compute_type")):
        raise ValueError("quality checkpoint used a different ASR setup")
    results.update(previous.get("clips", {}))
    print(f"ASR: large-v3 on {device} with {precision} ({len(items)} WAV files)", flush=True)
    by_key = {(task["phase"], task["model"], task["threads"], case["id"]): (task, case)
              for task, case in items}
    transcripts.update({(row["pcm_sha256"], row["language"]): row["transcript_raw"] for row in results.values()})
    new_asr_passes = 0
    pair_distances = {}
    features = {}
    filters = tools.mel_filters(44100)

    def bands(case):
        digest = case["pcm_sha256"]
        if digest not in features:
            pcm, rate = read_audio(root/case["wav"])
            assert rate == 44100
            features[digest] = tools.mel_power(pcm, filters)
        return features[digest]

    for task, case in items:
        clip = case["wav"]
        if clip in results:
            continue
        meta = case_by_id[case["id"]]
        speech_key = (case["pcm_sha256"], meta["language"])
        if speech_key not in transcripts:
            pcm, rate = read_audio(root / clip)
            transcripts[speech_key] = tools.transcribe(model, pcm, rate, meta["language"])
            new_asr_passes += 1
        transcript = transcripts[speech_key]
        ref_words, decoded = words(meta["text"]), words(transcript)
        word_edits, omissions, additions, substitutions, repeats = edits(ref_words, decoded)
        ref_chars, decoded_chars = "".join(ref_words), "".join(decoded)
        char_edits = tools.edit_distance(ref_chars, decoded_chars)
        reference_phase = "low" if task["phase"] == "low" else "main" if task["steps"] == 8 else None
        internal_id = "01-original-fp32" if task["model"][:2] in ("01","02") else "03-tiny-fp32"
        references = {}
        for name, model_id in (("original_fp32", "01-original-fp32"), ("within_runtime_fp32", internal_id)):
            reference = by_key.get((reference_phase, model_id, task["threads"], case["id"]))
            if reference is None:
                continue
            _, ref = reference
            fingerprint = (ref["pcm_sha256"], case["pcm_sha256"])
            if fingerprint not in pair_distances:
                pair_distances[fingerprint] = dict(rmse_db=0.0,mae_db=0.0) if fingerprint[0] == fingerprint[1] else log_mel_distance(bands(ref),bands(case))
            references[name] = dict(reference_wav=ref["wav"], **pair_distances[fingerprint],
                                    duration_delta_ms=1000*(case["first"]["samples"]-ref["first"]["samples"])/44100)
        results[clip] = dict(model=task["model"], phase=task["phase"], steps=task["steps"], threads=task["threads"],
                             case=case["id"], language=meta["language"], role=meta["role"],
                             wav=clip, pcm_sha256=case["pcm_sha256"], text_raw=meta["text"], transcript_raw=transcript,
                             reference_normalized=" ".join(ref_words), transcript_normalized=" ".join(decoded),
                             word_edits=word_edits, reference_words=len(ref_words), wer=word_edits/len(ref_words),
                             char_edits=char_edits, reference_chars=len(ref_chars), cer=char_edits/len(ref_chars),
                             possible_omissions=omissions, possible_insertions=additions, substitutions=substitutions,
                             adjacent_repeats=repeats, duration_s=case["first"]["samples"]/44100,
                             peak=case["peak"], clipping_ratio=case["clipping_ratio"], silence_ratio=case["silence_ratio"],
                             nan_inf=case["nan_inf"], log_mel=references)
        save(results_path, {"asr":asr,"clips":results})
        print(f"quality {len(results)}/{len(items)} {clip}", flush=True)
    if reuse_from is not None:
        env["wav_reuse"]["new_asr_passes"] = new_asr_passes
        save(env_path, env)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", required=True)
    parser.add_argument("model", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("language")
    argv = parser.parse_args()
    probe(argv.model, argv.wav, argv.language)
