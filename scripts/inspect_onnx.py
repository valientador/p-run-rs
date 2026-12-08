"""Inspect the public Supertonic 3 graphs before changing the native operators."""

import argparse
from collections import Counter
from pathlib import Path

import onnx
from onnx import helper

GRAPHS = ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")


def describe(value):
    tensor = value.type.tensor_type
    dims = [
        dim.dim_param if dim.HasField("dim_param") else dim.dim_value
        for dim in tensor.shape.dim
    ]
    return f"{value.name}: {onnx.TensorProto.DataType.Name(tensor.elem_type)} {dims}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx_dir", type=Path)
    parser.add_argument("--nodes", action="store_true", help="Print every node and its attributes")
    args = parser.parse_args()
    for name in GRAPHS:
        model = onnx.load(args.onnx_dir / f"{name}.onnx", load_external_data=False)
        graph = model.graph
        print(f"\n{name} · opset {[(item.domain, item.version) for item in model.opset_import]}")
        for value in graph.input:
            print(" in", describe(value))
        for value in graph.output:
            print("out", describe(value))
        print("ops", dict(sorted(Counter(node.op_type for node in graph.node).items())))
        print("weights", len(graph.initializer), "tensors")
        if args.nodes:
            for weight in graph.initializer:
                print(" tensor", weight.name, list(weight.dims),
                      onnx.TensorProto.DataType.Name(weight.data_type))
            for node in graph.node:
                attrs = {}
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.TENSOR:
                        attrs[attr.name] = (list(attr.t.dims),
                                            onnx.TensorProto.DataType.Name(attr.t.data_type))
                    elif attr.type == onnx.AttributeProto.GRAPH:
                        attrs[attr.name] = [sub.op_type for sub in attr.g.node]
                    else:
                        attrs[attr.name] = helper.get_attribute_value(attr)
                print(" ", node.op_type, node.name, list(node.input), list(node.output), attrs)


if __name__ == "__main__":
    main()
