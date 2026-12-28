"""Shared pytest fixtures generating a tiny synthetic CNN ONNX model and .npz bundles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import pytest


@dataclass(slots=True)
class SyntheticAssets:
    onnx_path: Path
    calib_npz: Path
    val_npz: Path
    input_name: str = "images"
    output_name: str = "logits"


def build_tiny_cnn_onnx(out_path: Path, *, opset: int = 17) -> Path:
    """Build a deterministic tiny CNN: Conv -> Relu -> GlobalAveragePool -> Flatten -> Gemm."""
    rng = np.random.default_rng(42)

    conv_w = rng.normal(0.0, 0.2, size=(8, 3, 3, 3)).astype(np.float32)
    conv_b = rng.normal(0.0, 0.05, size=(8,)).astype(np.float32)
    fc_w = rng.normal(0.0, 0.2, size=(4, 8)).astype(np.float32)
    fc_b = np.zeros((4,), dtype=np.float32)

    initializers = [
        numpy_helper.from_array(conv_w, name="conv.weight"),
        numpy_helper.from_array(conv_b, name="conv.bias"),
        numpy_helper.from_array(fc_w, name="head.fc.weight"),
        numpy_helper.from_array(fc_b, name="head.fc.bias"),
    ]

    nodes = [
        helper.make_node(
            "Conv",
            inputs=["images", "conv.weight", "conv.bias"],
            outputs=["conv_out"],
            name="stem_conv",
            kernel_shape=[3, 3],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("Relu", inputs=["conv_out"], outputs=["relu_out"], name="stem_relu"),
        helper.make_node(
            "GlobalAveragePool",
            inputs=["relu_out"],
            outputs=["gap_out"],
            name="gap",
        ),
        helper.make_node(
            "Flatten",
            inputs=["gap_out"],
            outputs=["flat_out"],
            name="flatten",
            axis=1,
        ),
        helper.make_node(
            "Gemm",
            inputs=["flat_out", "head.fc.weight", "head.fc.bias"],
            outputs=["logits"],
            name="head_gemm",
            transB=1,
        ),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="tiny_cnn",
        inputs=[
            helper.make_tensor_value_info("images", TensorProto.FLOAT, ["batch", 3, 16, 16]),
        ],
        outputs=[
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 4]),
        ],
        initializer=initializers,
    )

    model = helper.make_model(
        graph,
        producer_name="quantbench-tests",
        opset_imports=[helper.make_opsetid("", opset)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return out_path


@pytest.fixture()
def synthetic_assets(tmp_path: Path) -> SyntheticAssets:
    """Create a synthetic ONNX model plus uncompressed calibration and validation .npz files."""
    rng = np.random.default_rng(123)
    onnx_path = build_tiny_cnn_onnx(tmp_path / "tiny_cnn.onnx", opset=17)

    calib_npz = tmp_path / "calib.npz"
    val_npz = tmp_path / "val.npz"

    np.savez(calib_npz, images=rng.uniform(0.0, 1.0, size=(8, 3, 16, 16)).astype(np.float32))
    np.savez(val_npz, images=rng.uniform(0.0, 1.0, size=(6, 3, 16, 16)).astype(np.float32))

    return SyntheticAssets(onnx_path=onnx_path, calib_npz=calib_npz, val_npz=val_npz)
