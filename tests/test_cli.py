"""Unit tests for QuantBench CLI commands."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner
import yaml

from quantbench.cli import app
from tests.conftest import SyntheticAssets

runner = CliRunner()


def test_cli_validate_sample_config() -> None:
    result = runner.invoke(app, ["validate-config", "configs/yolov8n_int8.yaml"])
    assert result.exit_code == 0
    assert "yolov8n_int8_experiment" in result.stdout


def test_cli_validate_config_with_check_files(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "valid_exp.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "tiny_cnn_check",
                "model": {
                    "onnx_path": str(synthetic_assets.onnx_path),
                    "opset_min": 17,
                    "input_shapes": {
                        "images": {
                            "min": [1, 3, 16, 16],
                            "opt": [2, 3, 16, 16],
                            "max": [8, 3, 16, 16],
                        }
                    },
                },
                "data": {
                    "calibration_npz": str(synthetic_assets.calib_npz),
                    "validation_npz": str(synthetic_assets.val_npz),
                },
                "quantization": {"precisions": ["fp32", "int8"]},
                "backends": [{"name": "openvino", "runner": "uv"}],
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate-config", str(cfg_path), "--check-files"])
    assert result.exit_code == 0
    assert "tiny_cnn_check" in result.stdout


def test_cli_validate_config_rejects_unknown_input_shape_name(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "bad_input_name.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "bad_input",
                "model": {
                    "onnx_path": str(synthetic_assets.onnx_path),
                    "input_shapes": {
                        "wrong_tensor_name": {
                            "min": [1, 3, 16, 16],
                            "opt": [1, 3, 16, 16],
                            "max": [1, 3, 16, 16],
                        }
                    },
                },
                "data": {"validation_npz": str(synthetic_assets.val_npz)},
                "quantization": {"precisions": ["fp32"]},
                "backends": [{"name": "openvino", "runner": "uv"}],
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate-config", str(cfg_path), "--check-files"])
    assert result.exit_code == 1
    assert "unknown ONNX inputs" in result.stderr
