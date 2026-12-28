"""Unit tests for ONNX graph validation and preparation."""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from quantbench.graph_prep import prepare_onnx_graph
from tests.conftest import SyntheticAssets, build_tiny_cnn_onnx


def test_prepare_onnx_graph_valid(synthetic_assets: SyntheticAssets, tmp_path: Path) -> None:
    out_onnx = tmp_path / "prepared" / "model.onnx"
    info = prepare_onnx_graph(
        synthetic_assets.onnx_path,
        out_path=out_onnx,
        opset_min=17,
        simplify=False,
    )
    assert out_onnx.is_file()
    assert info.onnx_path == out_onnx
    assert info.opset_version == 17
    assert info.inputs == {"images": ["batch", 3, 16, 16]}
    assert info.outputs == ["logits"]
    assert info.simplified is False


def test_prepare_onnx_graph_rejects_old_opset(tmp_path: Path) -> None:
    old_model = build_tiny_cnn_onnx(tmp_path / "old_opset.onnx", opset=13)
    with pytest.raises(ValueError, match="opset 13 is below required opset_min=17"):
        prepare_onnx_graph(old_model, opset_min=17)


def test_prepare_onnx_graph_missing_onnxsim_error(
    synthetic_assets: SyntheticAssets,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _fake_import(name: str, *args: object, **kwargs: object) -> object:
        if name == "onnxsim":
            raise ImportError("No module named 'onnxsim'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fake_import)

    with pytest.raises(RuntimeError, match="quantbench\\[simplify\\]"):
        prepare_onnx_graph(synthetic_assets.onnx_path, simplify=True)
