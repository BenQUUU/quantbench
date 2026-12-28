"""Unit tests for ExecutionRunner logging and UvVenvRunner command orchestration."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from quantbench.config import BenchmarkConfig, JobConfig, QuantizationConfig
from quantbench.runners import UvVenvRunner, WorkerExecutionError
from quantbench.runners.base import run_logged_subprocess


def _sample_job(tmp_path: Path) -> JobConfig:
    return JobConfig(
        run_id="test_run",
        backend="openvino",
        precision="int8",
        onnx_path=str(tmp_path / "model.onnx"),
        calibration_npz=str(tmp_path / "calib.npz"),
        validation_npz=str(tmp_path / "val.npz"),
        quantization=QuantizationConfig(precisions=["int8"]),
        benchmark=BenchmarkConfig(warmup_ms=100, iterations=10, batch_size=1),
    )


def test_run_logged_subprocess_writes_log_and_raises_on_failure(tmp_path: Path) -> None:
    log_path = tmp_path / "worker.log"
    cmd = [sys.executable, "-c", "import sys; print('out msg'); sys.stderr.write('err msg\\n'); sys.exit(3)"]

    with pytest.raises(WorkerExecutionError) as exc_info:
        run_logged_subprocess(cmd, backend="openvino", step="build", log_path=log_path)

    assert exc_info.value.returncode == 3
    assert exc_info.value.log_path == log_path
    content = log_path.read_text(encoding="utf-8")
    assert "out msg" in content
    assert "err msg" in content
    assert "returncode=3" in content


def test_uv_runner_writes_resolved_job_and_invokes_uv(tmp_path: Path) -> None:
    fake_backends = tmp_path / "backends"
    ov_dir = fake_backends / "openvino"
    ov_dir.mkdir(parents=True)
    worker_py = ov_dir / "worker.py"
    worker_py.write_text("# dummy worker\n", encoding="utf-8")

    out_dir = tmp_path / "runs" / "r1" / "openvino_int8"
    job = _sample_job(tmp_path)

    runner = UvVenvRunner(backends_root=fake_backends, uv_executable="uv")
    ok_proc = subprocess.CompletedProcess(args=["uv"], returncode=0, stdout="done\n", stderr="")

    with patch("quantbench.runners.base.subprocess.run", return_value=ok_proc) as mock_run:
        runner.run_step("build", job, out_dir)

    assert mock_run.call_count == 1
    called_cmd = mock_run.call_args.args[0]
    assert called_cmd[:5] == ["uv", "run", "--project", str(ov_dir.resolve()), "--frozen"]
    assert "build" in called_cmd

    saved_job = json.loads((out_dir / "job.json").read_text(encoding="utf-8"))
    assert Path(saved_job["onnx_path"]).is_absolute()
    assert (out_dir / "worker.log").is_file()
