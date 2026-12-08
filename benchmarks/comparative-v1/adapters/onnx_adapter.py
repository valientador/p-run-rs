"""Matched Supertonic 3 batch inference in a separate CPU-only ORT process."""
import ctypes as ct
import json
from pathlib import Path
import re
import statistics
import sys
import time
import unicodedata

import numpy as np
import onnxruntime as ort

GRAPH_FILES = ["duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx"]
LANGUAGES = "en ko ja ar bg cs da de el es et fi fr hi hr hu id it lt lv nl pl pt ro ru sk sl sv tr uk vi na".split()
IGNORED = re.compile("[\\\\©\U0001f1e6-\U0001f1ff\U0001f300-\U0001f64f\U0001f680-\U0001faff\u2600-\u27bf]")
SYMBOLS = str.maketrans({**dict.fromkeys("–‑—", "-"), **dict.fromkeys("_[]|/#→←", " "),
                         **dict.fromkeys("“”", '"'), **dict.fromkeys("‘’´`", "'")})
END_MARKS = ".!?;:,'\")]}…。 」』】〉》›»".replace(" ", "")


class Counters(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                ("peak", ct.c_size_t), ("working", ct.c_size_t), ("rest", ct.c_size_t * 6)]


def native_process(mask):
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ct.c_void_p
    process = kernel.GetCurrentProcess()
    kernel.SetProcessAffinityMask.argtypes = (ct.c_void_p, ct.c_size_t)
    kernel.K32GetProcessMemoryInfo.argtypes = (ct.c_void_p, ct.POINTER(Counters), ct.c_uint32)
    if mask and not kernel.SetProcessAffinityMask(process, mask):
        raise ct.WinError(ct.get_last_error())

    def memory():
        info = Counters(size=ct.sizeof(Counters))
        if not kernel.K32GetProcessMemoryInfo(process, ct.byref(info), info.size):
            raise ct.WinError(ct.get_last_error())
        return info.working, info.peak

    return memory


def chunks(text, language):
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language {language}")
    limit = 120 if language in ("ko", "ja") else 300
    current = ""
    for line in text.split("\n"):
        if not line.strip() and current:
            yield current
            current = ""
        for word in line.split():
            if current and len(current) + 1 + len(word) > limit:
                yield current
                current = ""
            while len(word) > limit:
                yield word[:limit]
                word = word[limit:]
            current = f"{current} {word}" if current else word
    if current:
        yield current


def tokenize(text, language, index):
    cleaned = IGNORED.sub("", unicodedata.normalize("NFKD", text)).translate(SYMBOLS)
    cleaned = cleaned.replace("@", " at ").replace("e.g.,", "for example, ").replace("i.e.,", "that is, ")
    for mark in ",.!?;:'":
        cleaned = cleaned.replace(" " + mark, mark)
    cleaned = re.sub(r"""(["'`])\1+""", r"\1", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        raise ValueError("empty text")
    if cleaned[-1] not in END_MARKS:
        cleaned += "."
    tagged = f"<{language}>{cleaned}</{language}>"
    return np.asarray([[index[ord(c)] if ord(c) < len(index) else -1 for c in tagged]], dtype=np.int64)


class Noise:
    """SplitMix64 followed by Box-Muller, consuming the same pairs as P-Run."""
    def __init__(self, seed):
        self.state = seed

    def latent(self, channels, frames):
        count = channels * frames
        size = (count + 1) // 2 * 2
        gamma = 0x9E3779B97F4A7C15
        z = np.arange(1, size + 1, dtype=np.uint64) * np.uint64(gamma) + np.uint64(self.state)
        self.state = (self.state + size * gamma) & 0xFFFFFFFFFFFFFFFF
        z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
        z ^= z >> 31
        u = ((z >> 12).astype(np.float64) + 0.5) / (1 << 52)
        radius = np.sqrt(-2 * np.log(u[::2]))
        angle = (2 * np.pi) * u[1::2]
        samples = np.empty(size, dtype=np.float32)
        samples[::2] = radius * np.cos(angle)
        samples[1::2] = radius * np.sin(angle)
        return samples[:count].reshape(1, channels, frames)


def clock():
    return time.perf_counter_ns() / 1e6


class Engine:
    def __init__(self, cfg):
        root = Path(cfg["original_root"])
        start = clock()
        tts = json.loads((root / "onnx/tts.json").read_text(encoding="utf-8"))
        self.index = json.loads((root / "onnx/unicode_indexer.json").read_text(encoding="utf-8"))
        parts = json.loads((root / "voice_styles" / f"{cfg['voice']}.json").read_text(encoding="utf-8"))
        self.style = {key: np.asarray(value["data"], dtype=np.float32).reshape(value["dims"])
                      for key, value in parts.items() if key in ("style_dp", "style_ttl")}
        compression = tts["ttl"]["chunk_compress_factor"]
        self.channels = tts["ttl"]["latent_dim"] * compression
        self.hop = tts["ae"]["base_chunk_size"] * compression
        self.sample_rate = tts["ae"]["sample_rate"]
        self.steps = cfg["steps"]
        self.speed = np.float32(cfg["speed"])
        self.seed = cfg["seed"]
        self.model_ms = clock() - start
        options = ort.SessionOptions()
        options.intra_op_num_threads = cfg["threads"]
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        replacement = Path(cfg["robbiemed_root"])
        paths = [(replacement if cfg["profile"] == "robbiemed" and 0 < i < 3 else root / "onnx") / file
                 for i, file in enumerate(GRAPH_FILES)]
        start = clock()
        self.dp, self.encoder, self.denoiser, self.vocoder = [
            ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"]) for path in paths
        ]
        self.session_ms = clock() - start

    def synthesize(self, text, language, trace=None):
        rng = Noise(self.seed)
        audio = []
        total = np.array([self.steps], dtype=np.float32)
        for chunk_i, chunk in enumerate(chunks(text, language)):
            ids = tokenize(chunk, language, self.index)
            mask = np.ones((1, 1, ids.shape[-1]), dtype=np.float32)
            common = {"text_ids": ids, "text_mask": mask}
            seconds = self.dp.run(None, {**common, "style_dp": self.style["style_dp"]})[0].reshape(-1)[0]
            samples = int((seconds / self.speed) * np.float32(self.sample_rate))
            if not 1 <= samples <= 120 * self.sample_rate:
                raise ValueError("duration predicted outside the supported range")
            frames = (samples + self.hop - 1) // self.hop
            embedding = self.encoder.run(None, {**common, "style_ttl": self.style["style_ttl"]})[0]
            latent = rng.latent(self.channels, frames)
            if trace is not None:
                trace.append((ids, latent, float(seconds), samples))
            params = {"text_emb": embedding, "style_ttl": self.style["style_ttl"], "text_mask": mask,
                      "latent_mask": np.ones((1, 1, frames), dtype=np.float32), "total_step": total}
            for step in range(self.steps):
                latent = self.denoiser.run(None, {
                    **params, "noisy_latent": latent, "current_step": np.array([step], dtype=np.float32)
                })[0]
            wav = self.vocoder.run(None, {"latent": latent})[0].reshape(-1)
            if len(wav) < samples:
                raise ValueError("vocoder output shorter than predicted")
            if chunk_i:
                audio.append(np.zeros(self.sample_rate * 3 // 10, dtype=np.float32))
            audio.append(wav[:samples])
        return np.concatenate(audio)


def main():
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    output = Path(cfg["output"])
    mem = native_process(cfg["affinity"])
    baseline = mem()[0]
    engine = Engine(cfg)
    print(json.dumps({"model_ms": engine.model_ms, "session_ms": engine.session_ms,
                      "baseline_bytes": baseline, "post_load_bytes": mem()[0]}), flush=True)
    for case in cfg["cases"]:
        case_id, language, text = (case[key] for key in ("id", "language", "text"))
        if cfg["mode"] == "trace":
            items = []
            engine.synthesize(text, language, trace=items)
            for i, (ids, noise, duration, _) in enumerate(items):
                for name, array in [("text_ids", ids), ("noise", noise), ("duration", [duration])]:
                    np.asarray(array, dtype="<f4").tofile(output / f"{case_id}-{i}-{name}.f32")
            continue
        count = 1 if case["role"] == "stress" else 1 + cfg["warmup"] + cfg["runs"]
        i = 0
        measured = []
        while i < count:
            start = clock()
            result = engine.synthesize(text, language)
            elapsed = clock() - start
            if not len(result) or not np.isfinite(result).all():
                raise ValueError("invalid PCM")
            if i == 0:
                result.astype("<f4", copy=False).tofile(output / f"{case_id}.f32")
            print(json.dumps({"case": case_id, "index": i, "ms": elapsed, "ttfa_ms": None, "chunks": None,
                              "samples": len(result), "rate": engine.sample_rate, "peak_bytes": mem()[1]}), flush=True)
            if i > cfg["warmup"]:
                measured.append(elapsed)
                if len(measured) == cfg["runs"] and len(measured) > 1:
                    if statistics.stdev(measured) / statistics.mean(measured) > cfg["retry_cv"]:
                        count += cfg["runs"]
            i += 1


if __name__ == "__main__":
    main()
