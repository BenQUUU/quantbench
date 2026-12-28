"""ONNX graph validation, opset verification, shape inference, and optional simplification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import onnx


@dataclass(slots=True)
class PreparedGraphInfo:
    onnx_path: Path
    opset_version: int
    inputs: dict[str, list[int | str]]
    outputs: list[str]
    simplified: bool


def _extract_default_opset(model: onnx.ModelProto) -> int:
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            return int(opset.version)
    raise ValueError("ONNX model does not declare a default ai.onnx opset import")


def _extract_tensor_shape(value_info: onnx.ValueInfoProto) -> list[int | str]:
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return []
    dims: list[int | str] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value") and dim.dim_value > 0:
            dims.append(int(dim.dim_value))
        elif dim.HasField("dim_param") and dim.dim_param:
            dims.append(dim.dim_param)
        else:
            dims.append("?")
    return dims


def prepare_onnx_graph(
    onnx_path: Path,
    out_path: Path | None = None,
    *,
    opset_min: int = 17,
    simplify: bool = False,
) -> PreparedGraphInfo:
    """Validate an ONNX model, run shape inference, and optionally simplify it."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    opset_version = _extract_default_opset(model)
    if opset_version < opset_min:
        raise ValueError(
            f"ONNX opset {opset_version} is below required opset_min={opset_min}"
        )

    model = onnx.shape_inference.infer_shapes(model)

    simplified = False
    if simplify:
        try:
            import onnxsim  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "onnxsim is not installed. Install optional extra 'quantbench[simplify]' "
                "or set model.simplify: false."
            ) from exc

        model, ok = onnxsim.simplify(model)
        if not ok:
            raise RuntimeError("onnxsim failed validation of the simplified ONNX model")
        simplified = True

    initializer_names = {init.name for init in model.graph.initializer}
    inputs = {
        inp.name: _extract_tensor_shape(inp)
        for inp in model.graph.input
        if inp.name not in initializer_names
    }
    outputs = [out.name for out in model.graph.output]

    target_path = onnx_path
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model, str(out_path))
        target_path = out_path

    return PreparedGraphInfo(
        onnx_path=target_path,
        opset_version=opset_version,
        inputs=inputs,
        outputs=outputs,
        simplified=simplified,
    )
