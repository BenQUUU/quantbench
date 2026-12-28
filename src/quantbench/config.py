"""Configuration models for YAML experiment configs and worker job contracts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Precision = Literal["fp32", "fp16", "int8"]
CalibrationMethod = Literal["minmax", "entropy", "percentile", "smoothquant"]
BackendName = Literal["openvino", "tensorrt"]
RunnerType = Literal["uv", "docker"]
PerformanceHint = Literal["latency", "throughput"]


class ShapeProfile(BaseModel):
    """Dynamic input shape profile (min/opt/max)."""

    model_config = ConfigDict(extra="forbid")

    min: list[int]
    opt: list[int]
    max: list[int]

    @model_validator(mode="after")
    def _validate_bounds(self) -> ShapeProfile:
        if not (len(self.min) == len(self.opt) == len(self.max)) or not self.min:
            raise ValueError("min, opt, and max shapes must be non-empty and have the same rank")
        for idx, (mn, op, mx) in enumerate(zip(self.min, self.opt, self.max, strict=True)):
            if mn <= 0 or op <= 0 or mx <= 0:
                raise ValueError(f"Shape dimensions must be positive (dim {idx})")
            if not (mn <= op <= mx):
                raise ValueError(
                    f"Expected min <= opt <= max at dim {idx}, got {mn} <= {op} <= {mx}"
                )
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    onnx_path: Path
    opset_min: int = Field(default=17, ge=1)
    simplify: bool = False
    input_shapes: dict[str, ShapeProfile] = Field(default_factory=dict)


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calibration_npz: Path | None = None
    validation_npz: Path
    labels_path: Path | None = None


class QuantizationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    precisions: list[Precision] = Field(default_factory=lambda: ["fp32", "int8"], min_length=1)
    calibration_method: CalibrationMethod = "minmax"
    num_calibration_samples: int = Field(default=200, gt=0)
    exclude_op_types: list[str] = Field(default_factory=list)
    exclude_name_patterns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_unique_precisions(self) -> QuantizationConfig:
        if len(set(self.precisions)) != len(self.precisions):
            raise ValueError(f"Duplicate entries in precisions: {self.precisions}")
        return self


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    warmup_ms: int = Field(default=2000, ge=0)
    iterations: int = Field(default=200, gt=0)
    batch_size: int = Field(default=1, gt=0)


class BackendConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: BackendName
    enabled: bool = True
    runner: RunnerType
    device: str = "CPU"
    hint: PerformanceHint = "latency"
    docker_image: str | None = None
    fp16_fallback: bool = True

    @model_validator(mode="after")
    def _validate_docker_fields(self) -> BackendConfig:
        if self.runner == "docker" and not self.docker_image:
            raise ValueError(f"Backend '{self.name}' uses docker runner and requires docker_image")
        return self


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_sqnr_db: float = 20.0
    min_cosine_sim: float = Field(default=0.99, ge=-1.0, le=1.0)
    task_plugin: str | None = None

    @model_validator(mode="after")
    def _validate_plugin_spec(self) -> EvaluationConfig:
        if self.task_plugin is not None:
            module_path, sep, func_name = self.task_plugin.rpartition(":")
            if not sep or not module_path.strip() or not func_name.strip():
                raise ValueError(
                    "task_plugin must follow '<path_to_py>:<function_name>' format"
                )
        return self


class ExperimentConfig(BaseModel):
    """Top-level YAML experiment configuration."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = Field(min_length=1)
    model: ModelConfig
    data: DataConfig
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    backends: list[BackendConfig] = Field(min_length=1)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def _validate_int8_requirements(self) -> ExperimentConfig:
        if "int8" in self.quantization.precisions and self.data.calibration_npz is None:
            raise ValueError("data.calibration_npz is required when 'int8' precision is enabled")
        return self


class JobConfig(BaseModel):
    """JSON contract serialized to job.json for isolated backend workers.

    Paths are stored as strings so DockerRunner can emit POSIX container paths
    even when the orchestrator runs on Windows.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str
    backend: BackendName
    precision: Precision
    onnx_path: str
    calibration_npz: str | None = None
    validation_npz: str
    input_shapes: dict[str, ShapeProfile] = Field(default_factory=dict)
    quantization: QuantizationConfig
    benchmark: BenchmarkConfig
    device: str = "CPU"
    hint: PerformanceHint = "latency"
    fp16_fallback: bool = True


def load_config(config_path: Path, *, check_files: bool = False) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping at top level in {config_path}")

    cfg = ExperimentConfig.model_validate(raw)

    if check_files:
        required_paths: list[tuple[str, Path]] = [
            ("model.onnx_path", cfg.model.onnx_path),
            ("data.validation_npz", cfg.data.validation_npz),
        ]
        if cfg.data.calibration_npz is not None:
            required_paths.append(("data.calibration_npz", cfg.data.calibration_npz))
        if cfg.data.labels_path is not None:
            required_paths.append(("data.labels_path", cfg.data.labels_path))

        missing = [f"{label} ({path})" for label, path in required_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing referenced files: " + ", ".join(missing))

    return cfg
