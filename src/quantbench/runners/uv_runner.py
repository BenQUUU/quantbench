"""Runner executing backend workers inside an isolated uv project environment."""

from __future__ import annotations

from pathlib import Path

from quantbench.config import JobConfig
from quantbench.runners.base import ExecutionRunner, WorkerStep, run_logged_subprocess

_DEFAULT_BACKENDS_ROOT = Path(__file__).resolve().parents[3] / "backends"


class UvVenvRunner(ExecutionRunner):
    """Run a backend worker via `uv run --project backends/<name> --frozen`."""

    def __init__(
        self,
        *,
        backends_root: Path | None = None,
        uv_executable: str = "uv",
    ) -> None:
        self.backends_root = (backends_root or _DEFAULT_BACKENDS_ROOT).resolve()
        self.uv_executable = uv_executable

    def _write_host_job(self, job: JobConfig, out_dir: Path) -> Path:
        resolved_out = out_dir.resolve()
        resolved_out.mkdir(parents=True, exist_ok=True)

        resolved_job = job.model_copy(
            update={
                "onnx_path": str(Path(job.onnx_path).resolve()),
                "validation_npz": str(Path(job.validation_npz).resolve()),
                "calibration_npz": (
                    str(Path(job.calibration_npz).resolve())
                    if job.calibration_npz is not None
                    else None
                ),
            }
        )
        job_path = resolved_out / "job.json"
        job_path.write_text(resolved_job.model_dump_json(indent=2), encoding="utf-8")
        return job_path

    def run_step(self, step: WorkerStep, job: JobConfig, out_dir: Path) -> None:
        project_dir = self.backends_root / job.backend
        worker_script = project_dir / "worker.py"
        if not worker_script.is_file():
            raise FileNotFoundError(f"Backend worker script not found: {worker_script}")

        resolved_out = out_dir.resolve()
        job_path = self._write_host_job(job, resolved_out)
        log_path = resolved_out / "worker.log"

        cmd = [
            self.uv_executable,
            "run",
            "--project",
            str(project_dir),
            "--frozen",
            "python",
            str(worker_script),
            step,
            "--job",
            str(job_path),
            "--out-dir",
            str(resolved_out),
        ]
        run_logged_subprocess(
            cmd,
            backend=job.backend,
            step=step,
            log_path=log_path,
        )
