"""Unit tests for cross-platform DockerRunner (Windows + POSIX path & user mapping)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
from unittest.mock import patch

from quantbench.config import BenchmarkConfig, JobConfig, QuantizationConfig
from quantbench.runners import DockerRunner


def _make_trt_job(tmp_path: Path) -> JobConfig:
    return JobConfig(
        run_id="trt_unit",
        backend="tensorrt",
        precision="int8",
        onnx_path=str(tmp_path / "models" / "yolov8n.onnx"),
        calibration_npz=str(tmp_path / "data" / "calib.npz"),
        validation_npz=str(tmp_path / "data" / "val.npz"),
        quantization=QuantizationConfig(precisions=["int8"]),
        benchmark=BenchmarkConfig(warmup_ms=100, iterations=10, batch_size=1),
        device="GPU",
    )


def _setup_fake_trt_backend(tmp_path: Path) -> Path:
    backends_dir = tmp_path / "backends"
    trt_dir = backends_dir / "tensorrt"
    trt_dir.mkdir(parents=True)
    (trt_dir / "worker.py").write_text("# dummy trt worker\n", encoding="utf-8")
    return backends_dir


def test_docker_runner_windows_omits_user_and_writes_posix_container_paths(
    tmp_path: Path,
) -> None:
    backends_dir = _setup_fake_trt_backend(tmp_path)
    out_dir = tmp_path / "runs" / "r1" / "tensorrt_int8"
    job = _make_trt_job(tmp_path)

    runner = DockerRunner(
        docker_image="quantbench-trt:latest",
        backends_root=backends_dir,
        is_posix=False,
    )
    ok_proc = subprocess.CompletedProcess(args=["docker"], returncode=0, stdout="ok\n", stderr="")

    with patch("quantbench.runners.base.subprocess.run", return_value=ok_proc) as mock_run:
        runner.run_step("build", job, out_dir)

    called_cmd = mock_run.call_args.args[0]
    assert "--gpus" in called_cmd
    assert "--user" not in called_cmd
    assert "quantbench-trt:latest" in called_cmd

    container_job = json.loads((out_dir / "job.container.json").read_text(encoding="utf-8"))
    assert container_job["onnx_path"] == "/workspace/in/model/yolov8n.onnx"
    assert container_job["validation_npz"] == "/workspace/in/val/val.npz"
    assert container_job["calibration_npz"] == "/workspace/in/calib/calib.npz"
    assert "\\" not in container_job["onnx_path"]


def test_docker_runner_posix_adds_uid_gid_user_flag(tmp_path: Path) -> None:
    backends_dir = _setup_fake_trt_backend(tmp_path)
    out_dir = tmp_path / "runs" / "r2" / "tensorrt_fp32"
    job = _make_trt_job(tmp_path).model_copy(update={"precision": "fp32", "calibration_npz": None})

    runner = DockerRunner(
        docker_image="quantbench-trt:latest",
        backends_root=backends_dir,
        is_posix=True,
    )
    with patch("quantbench.runners.docker_runner._get_posix_uid_gid", return_value=(1001, 1002)):
        cmd = runner.build_docker_command("benchmark", job, out_dir)

    user_idx = cmd.index("--user")
    assert cmd[user_idx + 1] == "1001:1002"

    container_job = json.loads((out_dir / "job.container.json").read_text(encoding="utf-8"))
    assert container_job["calibration_npz"] is None
