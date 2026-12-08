"""Compare native stage traces to the original Supertonic 3 CPU graphs."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from inspect_onnx import GRAPHS


def tensor(directory, name):
    return np.fromfile(directory / f"0_{name}.f32", dtype="<f4")


def stats(actual, reference):
    actual = np.asarray(actual, dtype=np.float64).ravel()
    reference = np.asarray(reference, dtype=np.float64).ravel()
    if actual.shape != reference.shape:
        raise ValueError(f"tensor sizes differ: {actual.size} vs {reference.size}")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("non-finite output")
    delta = actual - reference
    norm = np.linalg.norm(actual) * np.linalg.norm(reference)
    return (float(np.dot(actual, reference) / norm) if norm else float(not np.any(delta)),
            float(np.max(np.abs(delta))), float(np.mean(delta * delta)),
            float(np.linalg.norm(delta) / max(np.linalg.norm(reference), 1e-20)))


def report(name, actual, reference):
    cosine, peak, mse, rel = stats(actual, reference)
    print(f"{name:26s} cos={cosine:.7f} max={peak:.6g} MSE={mse:.6g} relative L2={rel:.6g}")
    return rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("trace", type=Path, help="Directory written by p-run --trace for one chunk")
    parser.add_argument("--voice", default="M1")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--require-fp32", action="store_true", help="Fail on FP32 parity drift")
    parser.add_argument("--reference", type=Path, help="Save the end-to-end reference as f32")
    args = parser.parse_args()

    voice = json.loads((args.assets / "voice_styles" / f"{args.voice}.json").read_text("utf-8"))
    style = {}
    for key in ("style_dp", "style_ttl"):
        style[key] = np.asarray(voice[key]["data"], dtype=np.float32).reshape(voice[key]["dims"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    sessions = [
        ort.InferenceSession(args.assets / "onnx" / f"{name}.onnx", sess_options=options,
                             providers=["CPUExecutionProvider"])
        for name in GRAPHS
    ]

    def run(stage, **inputs):
        return sessions[stage].run(None, inputs)[0]

    ids = tensor(args.trace, "text_ids").astype(np.int64)[None, :]
    mask = np.ones((1, 1, ids.shape[-1]), dtype=np.float32)
    dp = run(0, text_ids=ids, text_mask=mask, style_dp=style["style_dp"])
    text = run(1, text_ids=ids, text_mask=mask, style_ttl=style["style_ttl"])
    errors = [report("duration", tensor(args.trace, "duration"), dp),
              report("text encoder", tensor(args.trace, "text_emb"), text)]
    rust_text = tensor(args.trace, "text_emb").reshape(text.shape)
    native_latent = tensor(args.trace, "noise").reshape(1, 144, -1)
    latent = native_latent
    latent_mask = np.ones((1, 1, latent.shape[-1]), dtype=np.float32)
    total = np.array([args.steps], dtype=np.float32)
    for step in range(args.steps):
        feeds = dict(text_mask=mask, style_ttl=style["style_ttl"], latent_mask=latent_mask,
                     current_step=np.array([step], dtype=np.float32), total_step=total)
        isolated = run(2, noisy_latent=native_latent, text_emb=rust_text, **feeds)
        latent = run(2, noisy_latent=latent, text_emb=text, **feeds)
        native_latent = tensor(args.trace, f"latent_{step}").reshape(latent.shape)
        errors.append(report(f"estimator step {step + 1}", native_latent, isolated))
    wav = tensor(args.trace, "wav")
    errors.append(report("vocoder, same latent", wav, run(3, latent=native_latent)))
    reference = run(3, latent=latent)
    relative = report("end-to-end PCM", wav, reference)
    if args.reference:
        reference.astype("<f4").tofile(args.reference)
    if args.require_fp32 and (max(errors) > 0.001 or relative > 0.005):
        raise SystemExit("FP32 graph parity exceeded tolerance")


if __name__ == "__main__":
    main()
