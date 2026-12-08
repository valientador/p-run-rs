"""Unified PRK v1 (.prk) HolosTTS exporter and model inspector.

PRK (Pi + Rock, by 314rock) is the single universal, 64-byte-aligned binary model
container for P-Run across all supported architectures:
  - arch_id = 1 (`holos-v1`): HolosTTS
  - arch_id = 2 (`supertonic-3`): Supertonic 3

Every generated PRK binary embeds the exact 7-byte ASCII author tag `314rock`
(`33 31 34 72 6F 63 6B`, no NUL terminator) in metadata section `SEC_AUTHOR = 8`
without modifying any tensor payload or upstream model license/attribution.

Usage:
    # Export HolosTTS MLX bundle -> PRK:
    python scripts/export_prk.py holos .local/holos-models/mlx holostts-balanced.prk --profile balanced

    # Export Supertonic 3 ONNX assets directly to PRK:
    python scripts/export_supertonic.py .local/assets supertonic-3-compact.prk --profile compact

    # Inspect any PRK file and verify the 7-byte 314rock author tag:
    python scripts/export_prk.py inspect supertonic-3-compact.prk
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

# PRK v1 container constants (shared with src/prk.rs)
PRK_MAGIC = b"PRK\0"
PRK_AUTHOR = b"314rock"  # exact 7 ASCII bytes: 33 31 34 72 6F 63 6B (no NUL)
PRK_VERSION_MAJOR = 1
PRK_VERSION_MINOR = 0

ARCH_HOLOS_V1 = 1
ARCH_SUPERTONIC_V3 = 2

ARCH_NAMES = {
    ARCH_HOLOS_V1: "holos-v1",
    ARCH_SUPERTONIC_V3: "supertonic-3",
}

SEC_MODEL_CONFIG = 1
SEC_TOKENIZER = 2
SEC_VOICES = 3
SEC_TENSOR_DIR = 4
SEC_TENSOR_DATA = 5
SEC_QUANT_META = 6
SEC_SUPERTONIC_GRAPHS = 7
SEC_AUTHOR = 8

# Tensor kinds (matching P-Run Kind indices 0..=4)
KIND_F32 = 0
KIND_I64 = 1
KIND_F16 = 2
KIND_Q4 = 3
KIND_Q8 = 4

KIND_NAMES = {
    KIND_F32: "f32",
    KIND_I64: "i64",
    KIND_F16: "f16",
    KIND_Q4: "q4",
    KIND_Q8: "q8",
}
NAME_TO_KIND = {
    "f32": KIND_F32,
    "fp32": KIND_F32,
    "f16": KIND_F16,
    "fp16": KIND_F16,
    "q4": KIND_Q4,
    "q8": KIND_Q8,
}

TENSOR_FLAG_K_PADDED_32 = 1 << 0


def quantize_rows(array, kind: int) -> tuple[bytes, int, int]:
    """Store rows as blocks of 32 with a binary16 scale and signed 4-bit or 8-bit values."""
    import numpy as np
    rows = np.ascontiguousarray(array, dtype=np.float32).reshape(array.shape[0], -1)
    n_rows, width = rows.shape
    pad = (-width) % 32
    padded_width = width + pad
    blocks = np.pad(rows, ((0, 0), (0, pad))).reshape(-1, 32)
    if not np.isfinite(blocks).all():
        raise ValueError("non-finite model weights")
    if kind == KIND_Q4:
        lo, hi = -8, 7
        best_error = np.full(len(blocks), np.inf, dtype=np.float32)
        scales = np.zeros(len(blocks), dtype="<f2")
        values = np.zeros(blocks.shape, dtype=np.int8)
        for initial in (-blocks.max(axis=1) / 8, -blocks.min(axis=1) / 8):
            candidate = np.where(initial == 0, np.abs(blocks).max(axis=1) / 7, initial)
            for attempt in range(3):
                encoded_scale = candidate.astype("<f2")
                if not np.isfinite(encoded_scale).all():
                    raise ValueError("quantization scale exceeds binary16 range")
                step = encoded_scale.astype(np.float32)
                q = np.divide(
                    blocks,
                    step[:, None],
                    out=np.zeros_like(blocks),
                    where=step[:, None] != 0,
                )
                q = np.clip(np.rint(q), lo, hi)
                error = np.square(blocks - step[:, None] * q).sum(axis=1)
                better = error < best_error
                best_error[better] = error[better]
                scales[better] = encoded_scale[better]
                values[better] = q[better].astype(np.int8)
                if attempt < 2:
                    numerator = (blocks * q).sum(axis=1)
                    denominator = np.square(q).sum(axis=1)
                    candidate = np.divide(
                        numerator,
                        denominator,
                        out=step,
                        where=denominator != 0,
                    )
        codes = (values + 8).astype(np.uint8)
        packed = codes[:, :16] | (codes[:, 16:] << 4)
    elif kind == KIND_Q8:
        scales = (np.abs(blocks).max(axis=1) / 127).astype("<f2")
        if not np.isfinite(scales).all():
            raise ValueError("quantization scale exceeds binary16 range")
        scale = scales.astype(np.float32)
        quotients = np.divide(
            blocks,
            scale[:, None],
            out=np.zeros_like(blocks),
            where=scale[:, None] != 0,
        )
        packed = np.clip(np.rint(quotients), -127, 127).astype(np.int8)
    else:
        raise ValueError(f"unsupported quantized kind {kind}")
    packed_u8 = np.ascontiguousarray(packed).view(np.uint8)
    payload = np.empty((len(scales), packed_u8.shape[1] + 2), dtype=np.uint8)
    payload[:, :2] = scales.view(np.uint8).reshape(-1, 2)
    payload[:, 2:] = packed_u8
    return payload.tobytes(), n_rows, padded_width


def select_holos_kind(
    name: str,
    shape: tuple[int, ...],
    profile: str,
    overrides: list[tuple[str, int]],
) -> int:
    """Choose tensor storage kind for a HolosTTS parameter."""
    # Always keep 1D tensors (biases, norms, Snake alphas, thresholds) in F32.
    if len(shape) == 1:
        return KIND_F32
    # MultiScaleConvPE gate [4, 1, 1, 512] and tiny tensors (< 4096 params) stay F32.
    params = math.prod(shape)
    if params < 4096:
        return KIND_F32
    # Depthwise convs ([C, k, 1]) are tiny (< 1% params) and sensitive -> F32 in fp32 else F16.
    if len(shape) == 3 and shape[2] == 1:
        return KIND_F32 if profile == "fp32" else KIND_F16
    # Embeddings are tiny (~0.35 MiB FP32 each) and loaded via read_f32_vec -> always F32/F16.
    if "embedding" in name:
        return KIND_F32 if profile == "fp32" else KIND_F16
    # Style projections (FiLM / AdaLN fc) run once per utterance/window -> F32/F16.
    if ".film" in name or ".norm1.fc." in name or ".norm2.fc." in name:
        return KIND_F32 if profile == "fp32" else KIND_F16

    # Apply explicit longest-prefix overrides first (for Stage 2 ablation studies!).
    matched_override = None
    best_len = -1
    for prefix, kind in overrides:
        if name.startswith(prefix) and len(prefix) > best_len:
            matched_override = kind
            best_len = len(prefix)
    if matched_override is not None:
        return matched_override

    if profile == "fp32":
        return KIND_F32
    if profile == "fp16":
        return KIND_F16

    if profile in ("q8", "quality"):
        return KIND_Q8

    is_prosodic_path = (
        name.startswith("prosodic_text_encoder.")
        or name.startswith("duration_predictor.")
        or name.startswith("prosodic_predictor.")
    )
    is_prosody_tr = (
        name.startswith("prosodic_predictor.layers.")
        or name.startswith("prosodic_predictor.input_proj.")
    )
    is_generator = name.startswith("decoder.generator.")
    is_gen_resblock = name.startswith("decoder.generator.resblocks.")

    if profile == "balanced":
        # Empirically validated in Stage 2 (~121.1 MiB, F0 0.91 Hz, LogMel 1.74 dB vs ONNX INT8 308 MiB / 6.96 Hz / 2.84 dB):
        # Q8 on prosodic path (prosodic_text_encoder, duration_predictor, prosodic_predictor) & decoder.generator;
        # Q4 on acoustic text_encoder & decoder.encode/decode (isolated LogMel ~0.55 dB, SNR >25 dB).
        if is_prosodic_path or is_generator:
            return KIND_Q8
        return KIND_Q4

    if profile == "compact":
        # Empirically validated in Stage 2 (~116.2 MiB, F0 0.91 Hz, LogMel 1.94 dB):
        # Same as balanced, plus Q4 on decoder.generator.resblocks (53.7% FLOPs).
        if is_prosodic_path or (is_generator and not is_gen_resblock):
            return KIND_Q8
        return KIND_Q4

    if profile == "small":
        # Empirically validated in Stage 2 (~111.6 MiB, F0 2.54 Hz, LogMel 2.16 dB — still beats ONNX INT8):
        # Same as compact, plus Q4 on prosodic_predictor transformer layers.
        if (is_prosodic_path and not is_prosody_tr) or (is_generator and not is_gen_resblock):
            return KIND_Q8
        return KIND_Q4

    if profile == "mini":
        # Empirically validated in Stage 2 (~105.6 MiB, F0 3.55 Hz, LogMel 2.53 dB — beats ONNX INT8):
        # Q8 on duration_predictor, prosody F0/N heads & decoder.generator; Q4 elsewhere.
        is_dur_or_fn = (
            name.startswith("duration_predictor.")
            or name.startswith("prosodic_predictor.F0.")
            or name.startswith("prosodic_predictor.N.")
            or name.startswith("prosodic_predictor.F0_proj")
            or name.startswith("prosodic_predictor.N_proj")
        )
        if is_dur_or_fn or is_generator:
            return KIND_Q8
        return KIND_Q4

    if profile == "nano":
        # Empirically validated in Stage 2 (~93.6 MiB, 3.3x smaller than ONNX INT8, preferred by ear over ONNX INT8):
        # Q8 on prosody F0/N heads & decoder.generator; Q4 elsewhere.
        is_fn = (
            name.startswith("prosodic_predictor.F0.")
            or name.startswith("prosodic_predictor.N.")
            or name.startswith("prosodic_predictor.F0_proj")
            or name.startswith("prosodic_predictor.N_proj")
        )
        if is_fn or is_generator:
            return KIND_Q8
        return KIND_Q4

    raise ValueError(f"unknown profile {profile!r}")


def pack_tensor(array, kind: int) -> tuple[bytes, int, int, int]:
    """Return (payload_bytes, stored_rows, stored_width, flags)."""
    import numpy as np
    arr = np.ascontiguousarray(array, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("non-finite tensor values")
    if arr.ndim == 1:
        stored_rows = 1
        logical_width = arr.shape[0]
    else:
        stored_rows = arr.shape[0]
        logical_width = int(np.prod(arr.shape[1:]))

    if kind in (KIND_Q4, KIND_Q8):
        payload, rows, padded_width = quantize_rows(arr, kind)
        flags = TENSOR_FLAG_K_PADDED_32 if padded_width != logical_width else 0
        return payload, rows, padded_width, flags
    if kind == KIND_F16:
        with np.errstate(over="raise"):
            payload = arr.astype("<f2", copy=False).tobytes()
        return payload, stored_rows, logical_width, 0
    if kind == KIND_F32:
        payload = arr.astype("<f4", copy=False).tobytes()
        return payload, stored_rows, logical_width, 0
    raise ValueError(f"unsupported tensor kind {kind}")


def build_tokenizer_section(vocab: list[str]) -> bytes:
    buf = bytearray()
    # mode: 1 = Holos IPA char-level with boundary token id=0
    buf += struct.pack("<II", 1, len(vocab))
    for symbol in vocab:
        raw = symbol.encode("utf-8")
        buf += struct.pack("<H", len(raw))
        buf += raw
    return bytes(buf)


def build_voices_section(voices_npz: Path) -> tuple[bytes, int, int]:
    import numpy as np
    with np.load(voices_npz, allow_pickle=False) as archive:
        names = archive["names"].astype(str).tolist()
        values = np.ascontiguousarray(archive["values"], dtype="<f4")
    if values.ndim != 2 or len(names) != values.shape[0]:
        raise ValueError(f"invalid voices.npz shape {values.shape} vs {len(names)} names")
    if not np.isfinite(values).all():
        raise ValueError("voices contain NaN or Inf")
    count, dim = values.shape
    buf = bytearray()
    buf += struct.pack("<II", count, dim)
    for name, vec in zip(names, values, strict=True):
        raw = name.encode("utf-8")
        buf += struct.pack("<H", len(raw))
        buf += raw
        buf += vec.tobytes()
    return bytes(buf), count, dim


def align64(n: int) -> int:
    return (n + 63) & ~63


def write_prk_file(
    output: Path,
    arch_id: int,
    sample_rate: int,
    sections: list[tuple[int, bytes | None]],
    data_tmp_path: Path,
) -> None:
    """Write a 64-byte-aligned PRK v1 container atomically, streaming SEC_TENSOR_DATA."""
    tensor_data_len = data_tmp_path.stat().st_size
    header_len = 32 + 24 * len(sections)
    cursor = header_len
    table: list[tuple[int, int, int, int]] = []
    for sec_id, sec_bytes in sections:
        cursor = align64(cursor)
        length = tensor_data_len if sec_bytes is None else len(sec_bytes)
        table.append((sec_id, 0, cursor, length))
        cursor += length

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".part.", delete=False) as out_tmp:
        out_tmp_path = Path(out_tmp.name)
    try:
        with out_tmp_path.open("wb") as out_f:
            out_f.write(
                struct.pack(
                    "<4sHHIIIIQ",
                    PRK_MAGIC,
                    PRK_VERSION_MAJOR,
                    PRK_VERSION_MINOR,
                    arch_id,
                    0,  # flags
                    sample_rate,
                    len(sections),
                    0,  # reserved
                )
            )
            for sec_id, sflags, offset, length in table:
                out_f.write(struct.pack("<IIQQ", sec_id, sflags, offset, length))

            for (_sec_id, sec_bytes), (_, _, offset, _) in zip(sections, table, strict=True):
                pad = offset - out_f.tell()
                if pad:
                    out_f.write(b"\0" * pad)
                if sec_bytes is not None:
                    out_f.write(sec_bytes)
                else:
                    with data_tmp_path.open("rb") as df:
                        while True:
                            chunk = df.read(8 * 1024 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)
        out_tmp_path.replace(output)
    finally:
        out_tmp_path.unlink(missing_ok=True)


def export_holos_prk(
    mlx_dir: Path,
    output: Path,
    profile: str,
    overrides: list[tuple[str, int]],
    source_rev: str,
) -> None:
    from safetensors import safe_open

    config_path = mlx_dir / "config.json"
    weights_path = mlx_dir / "model.safetensors"
    voices_path = mlx_dir / "voices.npz"

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("format") != "holos-mlx" or cfg.get("format_version") != 1:
        raise ValueError(f"expected holos-mlx v1 config in {config_path}")

    sample_rate = int(cfg["sample_rate"])
    model_config = {
        "arch": "holos-v1",
        "n_symbols": int(cfg["n_symbols"]),
        "sample_rate": sample_rate,
        "samples_per_frame": int(cfg["samples_per_frame"]),
        "context_frames": int(cfg["context_frames"]),
        "channels": 512,
        "style_dim": 128,
        "voice_dim": 256,
        "n_fft": 40,
        "hop_length": 10,
        "upsample_rates": [6, 5],
        "upsample_kernels": [12, 10],
        "resblock_kernels": [3, 7, 11],
        "dilations": [1, 3, 5],
        "harmonics": 9,
        "sine_amp": 0.1,
        "noise_std": 0.003,
        "voiced_threshold": 10.0,
        "source_model": "patriotyk/HolosTTS",
        "source_rev": source_rev,
        "license": "MIT",
        "attribution": "Original HolosTTS model by patriotyk (MIT License); packaged for P-Run in PRK v1.",
    }
    config_bytes = json.dumps(model_config, separators=(",", ":")).encode("utf-8")
    tokenizer_bytes = build_tokenizer_section(cfg["vocab"])
    voices_bytes, voice_count, voice_dim = build_voices_section(voices_path)

    dir_buf = bytearray()
    size_by_kind: Counter[int] = Counter()
    count_by_kind: Counter[int] = Counter()
    per_module_kinds: dict[str, Counter[str]] = {}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".data.", delete=False) as data_tmp:
        data_tmp_path = Path(data_tmp.name)
    try:
        with safe_open(str(weights_path), framework="numpy") as sf, data_tmp_path.open("wb") as df:
            keys = sorted(sf.keys())
            dir_buf += struct.pack("<I", len(keys))
            rel_offset = 0
            for name in keys:
                arr = sf.get_tensor(name)
                kind = select_holos_kind(name, tuple(arr.shape), profile, overrides)
                payload, stored_rows, stored_width, tflags = pack_tensor(arr, kind)

                pad_bytes = align64(rel_offset) - rel_offset
                if pad_bytes:
                    df.write(b"\0" * pad_bytes)
                    rel_offset += pad_bytes

                df.write(payload)
                data_len = len(payload)

                name_raw = name.encode("utf-8")
                dir_buf += struct.pack("<H", len(name_raw))
                dir_buf += name_raw
                dir_buf += struct.pack("<BBH", kind, arr.ndim, tflags)
                for dim in arr.shape:
                    dir_buf += struct.pack("<I", int(dim))
                dir_buf += struct.pack("<IIQQ", stored_rows, stored_width, rel_offset, data_len)

                rel_offset += data_len
                size_by_kind[kind] += data_len
                count_by_kind[kind] += 1
                mod = ".".join(name.split(".")[:2])
                per_module_kinds.setdefault(mod, Counter())[KIND_NAMES[kind]] += 1

        quant_meta = {
            "profile": profile,
            "overrides": {p: KIND_NAMES[k] for p, k in overrides},
            "source_repo": "patriotyk/HolosTTS/mlx",
            "source_rev": source_rev,
            "license": "MIT",
            "bytes_by_kind": {KIND_NAMES[k]: v for k, v in sorted(size_by_kind.items())},
            "tensors_by_kind": {KIND_NAMES[k]: v for k, v in sorted(count_by_kind.items())},
            "modules": {m: dict(c) for m, c in sorted(per_module_kinds.items())},
        }
        quant_meta_bytes = json.dumps(quant_meta, separators=(",", ":")).encode("utf-8")
        tensor_dir_bytes = bytes(dir_buf)

        sections: list[tuple[int, bytes | None]] = [
            (SEC_MODEL_CONFIG, config_bytes),
            (SEC_TOKENIZER, tokenizer_bytes),
            (SEC_VOICES, voices_bytes),
            (SEC_QUANT_META, quant_meta_bytes),
            (SEC_AUTHOR, PRK_AUTHOR),
            (SEC_TENSOR_DIR, tensor_dir_bytes),
            (SEC_TENSOR_DATA, None),
        ]
        write_prk_file(output, ARCH_HOLOS_V1, sample_rate, sections, data_tmp_path)
    finally:
        data_tmp_path.unlink(missing_ok=True)

    total_mib = output.stat().st_size / (1024 * 1024)
    print(f"{output}: {total_mib:.2f} MiB (PRK v1, arch=holos-v1, profile={profile}, voices={voice_count}x{voice_dim}, author=314rock)")
    print(
        "Tensor payloads (MiB): "
        + ", ".join(
            f"{KIND_NAMES[k]}={size_by_kind[k] / 2**20:.2f} ({count_by_kind[k]})"
            for k in (KIND_F32, KIND_F16, KIND_Q8, KIND_Q4)
            if count_by_kind[k]
        )
    )


def read_prk_summary(prk_path: Path, verify_hashes: list[str] | None = None) -> dict:
    raw = prk_path.read_bytes()
    if len(raw) < 32 or raw[:4] != PRK_MAGIC:
        raise ValueError(f"{prk_path} is not a PRK file")
    magic, maj, min_, arch_id, flags, sr, sec_count, reserved = struct.unpack_from("<4sHHIIIIQ", raw, 0)
    if maj != 1:
        raise ValueError(f"unsupported PRK major version {maj}")
    sections: dict[int, tuple[int, int]] = {}
    off = 32
    for _ in range(sec_count):
        sid, sflags, soff, slen = struct.unpack_from("<IIQQ", raw, off)
        off += 24
        sections[sid] = (soff, slen)

    author_bytes = b""
    if SEC_AUTHOR in sections:
        ao, al = sections[SEC_AUTHOR]
        author_bytes = raw[ao : ao + al]

    cfg_o, cfg_l = sections[SEC_MODEL_CONFIG]
    config = json.loads(raw[cfg_o : cfg_o + cfg_l].decode("utf-8"))
    quant_meta = None
    if SEC_QUANT_META in sections:
        qo, ql = sections[SEC_QUANT_META]
        quant_meta = json.loads(raw[qo : qo + ql].decode("utf-8"))

    dir_o, dir_l = sections[SEC_TENSOR_DIR]
    data_o, data_l = sections[SEC_TENSOR_DATA]
    p = dir_o
    tcount = struct.unpack_from("<I", raw, p)[0]
    p += 4
    kind_counts: Counter[str] = Counter()
    if verify_hashes is not None and len(verify_hashes) != tcount:
        raise RuntimeError(f"tensor count mismatch: {tcount} vs {len(verify_hashes)}")
    for idx in range(tcount):
        nlen = struct.unpack_from("<H", raw, p)[0]
        p += 2 + nlen
        kind, ndim, tflags = struct.unpack_from("<BBH", raw, p)
        p += 4 + 4 * ndim
        srows, swidth, roff, dlen = struct.unpack_from("<IIQQ", raw, p)
        p += 24
        kind_counts[KIND_NAMES[kind]] += 1
        if verify_hashes is not None:
            payload = raw[data_o + roff : data_o + roff + dlen]
            got = hashlib.sha256(payload).hexdigest()
            if got != verify_hashes[idx]:
                raise RuntimeError(f"tensor {idx} payload hash mismatch: {got} != {verify_hashes[idx]}")

    return {
        "path": str(prk_path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "version": f"{maj}.{min_}",
        "arch_id": arch_id,
        "arch": ARCH_NAMES.get(arch_id, f"unknown({arch_id})"),
        "sample_rate": sr,
        "sections": sorted(sections.keys()),
        "author_bytes": author_bytes,
        "author_hex": " ".join(f"{b:02X}" for b in author_bytes),
        "tensor_count": tcount,
        "tensors_by_kind": dict(kind_counts),
        "config": config,
        "quant_meta": quant_meta,
    }


def parse_override(raw: str) -> tuple[str, int]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"expected prefix=kind, got {raw!r}")
    prefix, kind_str = raw.split("=", 1)
    key = kind_str.strip().lower()
    if key not in NAME_TO_KIND:
        raise argparse.ArgumentTypeError(f"unknown kind {kind_str!r}; choose from f32, f16, q8, q4")
    return prefix.strip(), NAME_TO_KIND[key]


def main() -> None:
    # Backwards-compatible shorthand: `export_prk.py <mlx_dir> <out.prk> [--profile ...]`
    if len(sys.argv) >= 3 and sys.argv[1] not in ("holos", "inspect", "-h", "--help"):
        sys.argv.insert(1, "holos")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_holos = sub.add_parser("holos", help="Export HolosTTS MLX bundle to PRK v1 (.prk)")
    p_holos.add_argument("mlx_dir", type=Path, help="Directory with config.json, model.safetensors, voices.npz")
    p_holos.add_argument("output", type=Path, help="Output .prk file path")
    p_holos.add_argument(
        "--profile",
        choices=("fp32", "fp16", "q8", "quality", "balanced", "compact", "small", "mini", "nano"),
        default="balanced",
    )
    p_holos.add_argument(
        "--override",
        action="append",
        type=parse_override,
        default=[],
        help="Per-prefix quantization override, e.g. --override duration_predictor=q8",
    )
    p_holos.add_argument(
        "--source-rev",
        default="5d40fbaa99e55ebd3359a161bc86728ffdbd5c5f",
        help="Pinned Hugging Face revision SHA recorded in MODEL_CONFIG / QUANT_META",
    )

    p_insp = sub.add_parser("inspect", help="Inspect a .prk file and verify its 314rock author tag")
    p_insp.add_argument("prk_file", type=Path, help="Input .prk file")

    args = parser.parse_args()
    if args.cmd == "holos":
        export_holos_prk(args.mlx_dir, args.output, args.profile, args.override, args.source_rev)
    elif args.cmd == "inspect":
        info = read_prk_summary(args.prk_file)
        ok = info["author_bytes"] == PRK_AUTHOR
        print(
            f"PRK v{info['version']} | arch={info['arch']} ({info['arch_id']}) | sr={info['sample_rate']} Hz | "
            f"bytes={info['bytes']} ({info['bytes']/2**20:.2f} MiB) | tensors={info['tensor_count']} {info['tensors_by_kind']}"
        )
        print(
            f"Author tag: {info['author_bytes'].decode('ascii', 'replace')!r} [{info['author_hex']}] "
            f"(len={len(info['author_bytes'])}, valid_314rock={ok})"
        )
        print(f"SHA-256:    {info['sha256']}")
        print(f"License:    {info['config'].get('license')} | Source: {info['config'].get('source_model')}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
