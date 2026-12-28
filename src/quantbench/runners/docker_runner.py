"""Runner executing backend workers inside an isolated NVIDIA GPU Docker container."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath

from quantbench.config import JobConfig
from quantbench.runners.base import ExecutionRunner, WorkerStep, run_logged_subprocess

_DEFAULT_BACKENDS_ROOT = Path(__file__).resolve().parents[3] / "backends"


def _get_posix_uid_gid() -> tuple[int, int]:
    """Return host (uid, gid) on POSIX systems."""
    return os.getuid(), os.getgid()  # type: ignore[attr-defined]


class DockerRunner(ExecutionRunner):
    """Run a backend worker via `docker run --rm --gpus all` with POSIX path mapping."""

    def __init__(
        self,
        *,
        docker_image: str,
        backends_root: Path | None = None,
        docker_executable: str = "docker",
        is_posix: bool | None = None,
    ) -> None:
        if not docker_image:
            raise ValueError("docker_image must be non-empty for DockerRunner")
        self.docker_image = docker_image
        self.backends_root = (backends_root or _DEFAULT_BACKENDS_ROOT).resolve()
        self.docker_executable = docker_executable
        self.is_posix = (os.name != "nt") if is_posix is None else is_posix

    def _prepare_mounts_and_jobs(self, job: JobConfig, out_dir: Path) -> list[str]:
        resolved_out = out_dir.resolve()
        resolved_out.mkdir(parents=True, exist_ok=True)

        worker_script = (self.backends_root / job.backend / "worker.py").resolve()
        if not worker_script.is_file():
            raise FileNotFoundError(f"Backend worker script not found: {worker_script}")

        onnx_host = Path(job.onnx_path).resolve()
        val_host = Path(job.validation_npz).resolve()
        calib_host = Path(job.calibration_npz).resolve() if job.calibration_npz else None

        # Save host-path job.json for human debugging alongside container-mapped job.container.json.
        host_job = job.model_copy(
            update={
                "onnx_path": str(onnx_host),
                "validation_npz": str(val_host),
                "calibration_npz": str(calib_host) if calib_host is not None else None,
            }
        )
        (resolved_out / "job.json").write_text(
            host_job.model_dump_json(indent=2),
            encoding="utf-8",
        )

        container_onnx = str(PurePosixPath("/workspace/in/model") / onnx_host.name)
        container_val = str(PurePosixPath("/workspace/in/val") / val_host.name)
        container_calib = (
            str(PurePosixPath("/workspace/in/calib") / calib_host.name)
            if calib_host is not None
            else None
        )

        container_job = job.model_copy(
            update={
                "onnx_path": container_onnx,
                "validation_npz": container_val,
                "calibration_npz": container_calib,
            }
        )
        (resolved_out / "job.container.json").write_text(
            container_job.model_dump_json(indent=2),
            encoding="utf-8",
        )

        mounts = [
            f"{resolved_out}:/workspace/out",
            f"{worker_script}:/opt/quantbench/worker.py:ro",
            f"{onnx_host.parent}:/workspace/in/model:ro",
            f"{val_host.parent}:/workspace/in/val:ro",
        ]
        if calib_host is not None:
            mounts.append(f"{calib_host.parent}:/workspace/in/calib:ro")

        return mounts

    def build_docker_command(self, step: WorkerStep, job: JobConfig, out_dir: Path) -> list[str]:
        """Prepare job files and construct the `docker run` argument vector."""
        mounts = self._prepare_mounts_and_jobs(job, out_dir)

        cmd = [
            self.docker_executable,
            "run",
            "--rm",
            "--gpus",
            "all",
        ]
        if self.is_posix:
            uid, gid = _get_posix_uid_gid()
            cmd.extend(["--user", f"{uid}:{gid}"])

        for mount in mounts:
            cmd.extend(["-v", mount])

        cmd.extend(
            [
                self.docker_image,
                "python3",
                "/opt/quantbench/worker.py",
                step,
                "--job",
                "/workspace/out/job.container.json",
                "--out-dir",
                "/workspace/out",
            ]
        )
        return cmd

    def run_step(self, step: WorkerStep, job: JobConfig, out_dir: Path) -> None:
        resolved_out = out_dir.resolve()
        cmd = self.build_docker_command(step, job, resolved_out)
        run_logged_subprocess(
            cmd,
            backend=job.backend,
            step=step,
            log_path=resolved_out / "worker.log",
        )
