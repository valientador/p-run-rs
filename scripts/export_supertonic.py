"""Compile the upstream Supertonic 3 ONNX graphs directly into a PRK v1 package."""

import argparse
from collections import Counter
from io import BytesIO
import math
import json
from pathlib import Path
import struct
import tempfile
import unicodedata

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from export_prk import (
    ARCH_SUPERTONIC_V3, KIND_F16 as F16, KIND_F32 as F32, KIND_I64 as I64,
    KIND_NAMES, KIND_Q4 as Q4, KIND_Q8 as Q8, PRK_AUTHOR, SEC_AUTHOR,
    SEC_MODEL_CONFIG, SEC_QUANT_META, SEC_SUPERTONIC_GRAPHS, SEC_TENSOR_DATA,
    SEC_TENSOR_DIR, TENSOR_FLAG_K_PADDED_32, quantize_rows, write_prk_file,
)
from inspect_onnx import GRAPHS

OPS = """
Add BatchNormalization Cast Clip Concat ConstantOfShape Conv Cos Div Equal Erf
Exp Expand Gather Gemm LayerNormalization MatMul Mul Pad PRelu Pow Reciprocal
ReduceSum Relu Reshape Shape Sin Slice Softmax Softplus Split Squeeze Sub Tanh
Tile Transpose Unsqueeze Where PackedMatMul PackedGemm
""".split()


class Writer:
    def __init__(self, tensor_file):
        self.file = BytesIO()
        self.tensor_file = tensor_file
        self.tensor_dir = bytearray(4)
        self.count = 0
        self.sizes = Counter()
        self.kinds = Counter()

    def put(self, fmt, *values):
        self.file.write(struct.pack("<" + fmt, *values))

    def u32(self, *values):
        self.put(f"{len(values)}I", *values)

    def string(self, value):
        data = value.encode("utf-8")
        self.put("H", len(data))
        self.file.write(data)

    def numbers(self, values, code="I"):
        self.u32(len(values))
        self.put(f"{len(values)}{code}", *values)

    def tensor(self, array, kind=None):
        if array.dtype.kind in "biu":
            kind = I64
        elif kind is None:
            kind = F32
        rows, width = (array.shape[0], math.prod(array.shape[1:])) if array.ndim >= 2 else (1, array.size)
        flags = 0
        if kind in (Q4, Q8):
            data, rows, padded_width = quantize_rows(array, kind)
            if padded_width != width:
                flags = TENSOR_FLAG_K_PADDED_32
            width = padded_width
        else:
            if array.ndim >= 2 and not array.size:
                rows = width = 0
            with np.errstate(over="raise"):
                data = array.astype({F32: "<f4", F16: "<f2", I64: "<i8"}[kind],
                                    copy=False).tobytes()

        self.tensor_file.write(bytes(-self.tensor_file.tell() % 64))
        offset = self.tensor_file.tell()
        self.tensor_file.write(data)
        index = self.count
        name = f"blob.{index}".encode("ascii")
        self.tensor_dir += struct.pack("<H", len(name)) + name
        self.tensor_dir += struct.pack("<BBH", kind, array.ndim, flags)
        self.tensor_dir += struct.pack(f"<{array.ndim}I", *array.shape)
        self.tensor_dir += struct.pack("<IIQQ", rows, width, offset, len(data))
        self.sizes[kind] += len(data)
        self.kinds[kind] += 1
        self.count += 1
        return index

    def attribute(self, name, value):
        self.string(name)
        if isinstance(value, int):
            self.put("Bq", 0, value)
        elif isinstance(value, float):
            self.put("Bf", 1, value)
        elif isinstance(value, bytes):
            self.put("B", 2)
            self.string(value.decode("utf-8"))
        elif isinstance(value, list) and all(isinstance(x, int) for x in value):
            self.put("B", 3)
            self.numbers(value, "q")
        else:
            raise ValueError(f"unsupported attribute {name}: {value!r}")



def weight_kind(profile, graph, name, is_embedding, array):
    if profile == "fp32":
        return F32
    if graph == "duration_predictor":
        return F16 if profile == "small" and array.size >= 16384 else F32
    if is_embedding:
        return Q8
    if array.size < 16384:
        return F32
    if graph == "vocoder":
        if profile == "small" or (profile == "compact" and ".head.layer2." not in name):
            return Q8
        return F16
    if graph == "text_encoder":
        if profile == "small" and (".pwconv" in name or ".ffn_layers." in name):
            return Q4
        return Q8
    if profile == "int8" or (profile != "small" and ".pwconv" not in name):
        return Q8
    return Q4


def compile_graph(path, writer, profile):
    model = onnx.load(path)
    if [(item.domain, item.version) for item in model.opset_import] != [("", 19)]:
        raise ValueError(f"{path.name}: expected the Supertonic 3 opset-19 graph")
    graph = model.graph
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    nodes = []
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        op = node.op_type
        inputs = list(node.input)
        outputs = list(node.output)
        if node.domain:
            raise ValueError(f"unsupported operator domain {node.domain}")
        if op == "Constant":
            constants[outputs[0]] = numpy_helper.to_array(attrs["value"])
            continue
        if all(name in constants for name in inputs if name):
            evaluator = ReferenceEvaluator(node, opsets={"": 19})
            values = evaluator.run(None, {name: constants[name] for name in inputs if name})
            constants.update(zip(outputs, values, strict=True))
            continue
        if op == "ConstantOfShape":
            value = numpy_helper.to_array(attrs.pop("value")).item() if "value" in attrs else 0.0
            attrs["fill"] = value
        if op in ("MatMul", "Gemm", "Conv", "Gather") and inputs:
            weight_slot = 0 if op == "Gather" else 1
            weight_name = inputs[weight_slot]
            weight = constants.get(weight_name)
            is_embedding = op == "Gather" and weight is not None and weight.ndim == 2 \
                and weight.dtype.kind == "f" and attrs.get("axis", 0) == 0
            if weight is not None and (op != "Gather" or is_embedding):
                if op == "MatMul" and weight.ndim == 2:
                    weight = weight.T
                    op = "PackedMatMul"
                elif op == "Gemm" and weight.ndim == 2 and attrs.get("transA", 0) == 0:
                    if not attrs.pop("transB", 0):
                        weight = weight.T
                    op = "PackedGemm"
                if op in ("PackedMatMul", "PackedGemm", "Conv") or is_embedding:
                    kind = weight_kind(profile, path.stem, weight_name, is_embedding, weight)
                    if attrs.get("group", 1) != 1:
                        kind = F32
                    packed = f"@{op}/{weight_name}"
                    constants[packed] = (weight, kind)
                    inputs[weight_slot] = packed
        if op not in OPS:
            raise ValueError(f"{path.name}: unsupported operator {op}")
        nodes.append((op, node.name, inputs, outputs, attrs))

    inputs = [value.name for value in graph.input if value.name not in constants]
    outputs = [value.name for value in graph.output]
    used = dict.fromkeys([name for node in nodes for name in node[2] if name] + outputs)
    slots = {}

    def slot(name):
        return slots.setdefault(name, len(slots)) if name else 0xffffffff

    feeds = [(name, slot(name)) for name in inputs]
    bindings = []
    for name in used:
        if name in constants:
            value = constants[name]
            array, kind = value if isinstance(value, tuple) else (value, None)
            bindings.append((slot(name), writer.tensor(array, kind)))
    instructions = []
    for op, name, ins, outs, attrs in nodes:
        if any(value and value not in slots for value in ins):
            raise ValueError(f"{path.name}: unresolved input for {name}")
        instructions.append((OPS.index(op), name, [slot(value) for value in ins],
                             [slot(value) for value in outs], attrs))
    return len(slots), feeds, bindings, instructions, [slot(name) for name in outputs]


def write_graph(writer, graph):
    slots, feeds, bindings, nodes, outputs = graph
    writer.u32(slots, len(feeds))
    for name, slot in feeds:
        writer.string(name)
        writer.u32(slot)
    writer.u32(len(bindings))
    for slot, tensor in bindings:
        writer.u32(slot, tensor)
    writer.u32(len(nodes))
    for op, name, inputs, outputs, attrs in nodes:
        writer.put("B", op)
        writer.string(name)
        writer.numbers(inputs)
        writer.numbers(outputs)
        writer.u32(len(attrs))
        for key, value in attrs.items():
            writer.attribute(key, value)
    writer.numbers(outputs)


def write_unicode(writer, path):
    indexer = json.loads(path.read_text(encoding="utf-8"))
    writer.numbers(indexer, "h")
    decompositions = []
    combining = []
    for code in range(0x110000):
        ch = chr(code)
        # Rust expands the algorithmic Hangul syllables directly.
        if not 0xac00 <= code <= 0xd7a3:
            normalized = unicodedata.normalize("NFKD", ch)
            if normalized != ch:
                decompositions.append((code, [ord(c) for c in normalized]))
        rank = unicodedata.combining(ch)
        if rank:
            combining.append((code, rank))
    writer.u32(len(decompositions))
    for code, sequence in decompositions:
        writer.u32(code)
        writer.numbers(sequence)
    writer.u32(len(combining))
    for code, rank in combining:
        writer.put("IB", code, rank)


def export(assets, output, profile, source_rev):
    onnx_dir = assets / "onnx"
    config = json.loads((onnx_dir / "tts.json").read_text(encoding="utf-8"))
    styles = sorted((assets / "voice_styles").glob("*.json"))
    if not styles:
        raise ValueError("voice_styles must contain at least one official voice JSON file")
    audio = {
        "sample_rate": config["ae"]["sample_rate"],
        "hop": config["ae"]["base_chunk_size"],
        "compression": config["ttl"]["chunk_compress_factor"],
        "channels": config["ttl"]["latent_dim"],
    }
    if tuple(audio.values()) != (44100, 512, 6, 24):
        raise ValueError(f"unexpected Supertonic 3 audio configuration {audio}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name,
                                     suffix=".data", delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("wb") as file:
            writer = Writer(file)
            graphs = []
            for name in GRAPHS:
                graphs.append(compile_graph(onnx_dir / f"{name}.onnx", writer, profile))
                print(f"{name}: {len(graphs[-1][3])} instructions")
            voices = []
            for style in styles:
                data = json.loads(style.read_text(encoding="utf-8"))
                tensors = []
                for key, shape in (("style_ttl", (1, 50, 256)), ("style_dp", (1, 8, 16))):
                    dims = tuple(data[key]["dims"])
                    if dims != shape:
                        raise ValueError(f"{style}: {key} has shape {dims}, expected {shape}")
                    tensors.append(writer.tensor(np.asarray(data[key]["data"], dtype=np.float32)
                                                 .reshape(dims)))
                voices.append((style.stem, *tensors))
            struct.pack_into("<I", writer.tensor_dir, 0, writer.count)
            writer.u32(*audio.values())
            for graph in graphs:
                write_graph(writer, graph)
            writer.u32(len(voices))
            for name, ttl, dp in voices:
                writer.string(name)
                writer.u32(ttl, dp)
            write_unicode(writer, onnx_dir / "unicode_indexer.json")
        model_config = {
            "arch": "supertonic-3",
            **audio,
            "profile": profile,
            "source_model": "Supertone/supertonic-3",
            "source_rev": source_rev,
            "license": "bigscience-openrail-m",
            "attribution": "Copyright (c) 2026 Supertone Inc. (original model and voice presets); packaged for P-Run in PRK v1.",
        }
        quant_meta = {
            "profile": profile,
            "source_repo": model_config["source_model"],
            "source_rev": source_rev,
            "license": model_config["license"],
            "w4a8_capable": writer.kinds[Q4] > 0,
            "bytes_by_kind": {KIND_NAMES[k]: v for k, v in sorted(writer.sizes.items())},
            "tensors_by_kind": {KIND_NAMES[k]: v for k, v in sorted(writer.kinds.items())},
        }
        sections = [
            (SEC_MODEL_CONFIG, json.dumps(model_config, separators=(",", ":")).encode()),
            (SEC_QUANT_META, json.dumps(quant_meta, separators=(",", ":")).encode()),
            (SEC_AUTHOR, PRK_AUTHOR),
            (SEC_SUPERTONIC_GRAPHS, writer.file.getvalue()),
            (SEC_TENSOR_DIR, bytes(writer.tensor_dir)),
            (SEC_TENSOR_DATA, None),
        ]
        write_prk_file(output, ARCH_SUPERTONIC_V3, audio["sample_rate"], sections, temporary)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{output}: {output.stat().st_size / 2**20:.2f} MiB ({profile})")
    print("Tensor payloads (MiB): " + ", ".join(
        f"{name}={writer.sizes[kind] / 2**20:.2f}"
        for kind, name in enumerate(("FP32", "I64", "FP16", "Q4_0", "Q8"))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Directory containing onnx/ and voice_styles/")
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", choices=("balanced", "compact", "small", "int8", "fp32"),
                        default="compact")
    parser.add_argument("--source-rev", default="724fb5abbf5502583fb520898d45929e62f02c0b",
                        help="Upstream model revision recorded in PRK metadata")
    args = parser.parse_args()
    export(args.assets, args.output, args.profile, args.source_rev)


if __name__ == "__main__":
    main()
