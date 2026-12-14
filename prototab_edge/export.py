"""Export a strict ProtoTab-Edge state dict to a fixed-shape inference graph."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .model import ProtoTabEdge


def _check_shape(name, shape):
    if len(shape) > 4 or any(d <= 0 for d in shape):
        raise ValueError(f"Expected a static tensor of rank <= 4, got {name} {shape}")
    return len(shape)


def _onnx(model, inputs, path, signature):
    import onnx

    # The legacy tracer emits opset 17 directly, without a version downgrade.
    torch.onnx.export(
        model, inputs, str(path), opset_version=17, dynamo=False,
        input_names=["x", "attn_mask"], output_names=["logits"],
    )
    graph_model = onnx.shape_inference.infer_shapes(onnx.load(path), strict_mode=True, data_prop=True)
    onnx.checker.check_model(graph_model)
    graph = graph_model.graph
    if any(n.op_type in {"If", "Loop", "Scan"} for n in graph.node):
        raise ValueError("Unexpected control flow in ONNX graph")
    ranks = {}
    for tensor in graph.initializer:
        ranks[tensor.name] = _check_shape(tensor.name, tensor.dims)
    for value in [*graph.input, *graph.output, *graph.value_info]:
        tensor = value.type.tensor_type
        if not tensor.HasField("shape"):
            raise ValueError(f"Unknown rank for {value.name}")
        shape = [d.dim_value for d in tensor.shape.dim]
        ranks[value.name] = _check_shape(value.name, shape)
    if any(name and name not in ranks for n in graph.node for name in n.output):
        raise ValueError("ONNX shape inference missed intermediate tensors")
    dtype = onnx.TensorProto.FLOAT16 if inputs[0].dtype == torch.float16 else onnx.TensorProto.FLOAT
    io = [*graph.input, *graph.output]
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in io}
    if shapes != signature or any(v.type.tensor_type.elem_type != dtype for v in io):
        raise ValueError("Unexpected ONNX input or output signature")
    onnx.save(graph_model, path)
    return {"max_rank": max(ranks.values()), "ops": len(graph.node), "opset": 17}


def _coreml(model, inputs, path, signature):
    import coremltools as ct
    import numpy as np
    from coremltools.proto import FeatureTypes_pb2

    traced = torch.jit.trace(model, inputs)
    converted = ct.convert(
        traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16, skip_model_load=True,
        inputs=[ct.TensorType(name=name, shape=signature[name], dtype=np.float32)
                for name in ("x", "attn_mask")],
        outputs=[ct.TensorType(name="logits", dtype=np.float32)],
    )
    spec = converted.get_spec()
    io = [*spec.description.input, *spec.description.output]
    shapes = {v.name: list(v.type.multiArrayType.shape) for v in io}
    if shapes != signature or any(
        v.type.multiArrayType.dataType != FeatureTypes_pb2.ArrayFeatureType.FLOAT32
        or v.type.multiArrayType.WhichOneof("ShapeFlexibility") for v in io
    ):
        raise ValueError("Unexpected Core ML input or output signature")
    function = spec.mlProgram.functions["main"]
    ops = function.block_specializations[function.opset].operations
    if any(op.blocks or op.type in {"cond", "while_loop"} for op in ops):
        raise ValueError("Unexpected control flow in MIL graph")
    ranks = []
    for value in [*function.inputs, *(v for op in ops for v in op.outputs)]:
        tensor = value.type.tensorType
        if not value.type.HasField("tensorType") or len(tensor.dimensions) != tensor.rank:
            raise ValueError(f"Unknown MIL rank for {value.name}")
        ranks.append(_check_shape(value.name, [d.constant.size for d in tensor.dimensions]))
    converted.save(str(path))
    return {"max_rank": max(ranks), "ops": len(ops), "target": "iOS18"}


@torch.no_grad()
def export_model(checkpoint, output, *, num_classes=41, window=20, batch_size=1,
                 precision="fp16", format=None):
    """Validate a static graph and publish it only if the destination is unused.

    ONNX uses the requested precision at its boundary. Core ML computes in
    FP16 and accepts and returns FP32 arrays. Inputs are already preprocessed.
    """
    output = Path(output)
    target = {".onnx": "onnx", ".mlpackage": "coreml"}.get(output.suffix)
    if not target or (format is not None and format != target):
        raise ValueError("Choose an output ending in .onnx or .mlpackage matching the format")
    if precision not in ("fp16", "fp32") or (target == "coreml" and precision != "fp16"):
        raise ValueError("Choose fp16 or fp32 for ONNX, or fp16 for Core ML")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if os.path.lexists(output):
        raise FileExistsError(output)
    model = ProtoTabEdge(num_classes=num_classes, window=window).eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    dtype = torch.float16 if target == "onnx" and precision == "fp16" else torch.float32
    model.to(dtype=dtype)
    signature = {
        "x": [batch_size, window, 22],
        "attn_mask": [batch_size, 1, 1, window],
        "logits": [batch_size, num_classes],
    }
    x = torch.randn(signature["x"], generator=torch.Generator().manual_seed(0)).to(dtype)
    mask = torch.zeros(signature["attn_mask"], dtype=dtype)
    if window > 1:
        mask[..., -1] = -10000.0
    if not torch.isfinite(model(x, mask)).all():
        raise ValueError("Non-finite logits in the PyTorch export probe")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        path = Path(directory) / output.name
        if target == "onnx":
            audit = _onnx(model, (x, mask), path, signature)
            os.link(path, output)
        else:
            audit = _coreml(model, (x, mask), path, signature)
            shutil.copytree(path, output)
    return {
        "output": str(output), "format": target, "precision": precision,
        "io_dtype": str(dtype), "signature": signature,
        "parameters": sum(p.numel() for p in model.parameters()), **audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="PyTorch state dict")
    parser.add_argument("--output", required=True, type=Path, help="New .onnx or .mlpackage path")
    parser.add_argument("--format", choices=("onnx", "coreml"), help="Inferred from output suffix")
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--num-classes", type=int, default=41)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    print(json.dumps(export_model(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
