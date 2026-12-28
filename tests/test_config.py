"""Unit tests for configuration models and YAML loader."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError
import pytest
import yaml

from quantbench.config import ExperimentConfig, JobConfig, ShapeProfile, load_config


def test_load_sample_yolov8_config() -> None:
    cfg = load_config(Path("configs/yolov8n_int8.yaml"), check_files=False)
    assert cfg.run_name == "yolov8n_int8_experiment"
    assert cfg.quantization.precisions == ["fp32", "fp16", "int8"]
    assert len(cfg.backends) == 2


def test_shape_profile_bounds_validation() -> None:
    with pytest.raises(ValidationError, match="min <= opt <= max"):
        ShapeProfile(min=[2, 3, 16, 16], opt=[1, 3, 16, 16], max=[4, 3, 16, 16])


def test_int8_requires_calibration_npz() -> None:
    raw = {
        "run_name": "missing_calib",
        "model": {"onnx_path": "m.onnx"},
        "data": {"validation_npz": "val.npz"},
        "quantization": {"precisions": ["int8"]},
        "backends": [{"name": "openvino", "runner": "uv"}],
    }
    with pytest.raises(ValidationError, match="calibration_npz is required"):
        ExperimentConfig.model_validate(raw)


def test_docker_runner_requires_image() -> None:
    raw = {
        "run_name": "missing_image",
        "model": {"onnx_path": "m.onnx"},
        "data": {"validation_npz": "val.npz"},
        "quantization": {"precisions": ["fp32"]},
        "backends": [{"name": "tensorrt", "runner": "docker"}],
    }
    with pytest.raises(ValidationError, match="requires docker_image"):
        ExperimentConfig.model_validate(raw)


def test_plugin_spec_validation() -> None:
    raw = {
        "run_name": "bad_plugin",
        "model": {"onnx_path": "m.onnx"},
        "data": {"validation_npz": "val.npz"},
        "quantization": {"precisions": ["fp32"]},
        "backends": [{"name": "openvino", "runner": "uv"}],
        "evaluation": {"task_plugin": "plugins/no_function_name.py"},
    }
    with pytest.raises(ValidationError, match="task_plugin"):
        ExperimentConfig.model_validate(raw)


def test_check_files_raises_on_missing_paths(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "run_name": "missing_files",
                "model": {"onnx_path": str(tmp_path / "absent.onnx")},
                "data": {"validation_npz": str(tmp_path / "absent.npz")},
                "quantization": {"precisions": ["fp32"]},
                "backends": [{"name": "openvino", "runner": "uv"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="Missing referenced files"):
        load_config(cfg_file, check_files=True)


def test_job_config_preserves_posix_container_paths() -> None:
    cfg = load_config(Path("configs/yolov8n_int8.yaml"), check_files=False)
    job = JobConfig(
        run_id="run_001",
        backend="tensorrt",
        precision="int8",
        onnx_path="/workspace/in/model.onnx",
        calibration_npz="/workspace/in/calib.npz",
        validation_npz="/workspace/in/val.npz",
        input_shapes=cfg.model.input_shapes,
        quantization=cfg.quantization,
        benchmark=cfg.benchmark,
        device="GPU",
    )
    dumped = job.model_dump(mode="json")
    assert dumped["onnx_path"] == "/workspace/in/model.onnx"
