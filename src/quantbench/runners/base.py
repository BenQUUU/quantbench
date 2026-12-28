"""Abstract execution runner and subprocess logging helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
import shlex
import subprocess
from typing import Literal

from quantbench.config import JobConfig

WorkerStep = Literal["build", "benchmark", "infer"]
WORKER_STEPS: tuple[WorkerStep, ...] = ("build", "benchmark", "infer")


class WorkerExecutionError(RuntimeError):
    """Raised when an isolated backend worker step exits with a non-zero status."""

    def __init__(self, *, backend: str, step: str, returncode: int, log_path: Path) -> None:
        self.backend = backend
        self.step = step
        self.returncode = returncode
        self.log_path = log_path
        super().__init__(
            f"Worker '{backend}' failed during step '{step}' "
            f"(exit code {returncode}). Inspect log: {log_path}"
        )


def run_logged_subprocess(
    cmd: list[str],
    *,
    backend: str,
    step: str,
    log_path: Path,
    cwd: Path | None = None,
) -> None:
    """Execute a worker command with check=False and append stdout/stderr to worker.log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd_display = " ".join(shlex.quote(part) for part in cmd)

    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"=== [{backend}:{step}] LAUNCH ERROR ===\n")
            log_file.write(f"Command: {cmd_display}\n")
            log_file.write(f"OS error: {exc}\n\n")
        raise WorkerExecutionError(
            backend=backend,
            step=step,
            returncode=-1,
            log_path=log_path,
        ) from exc

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"=== [{backend}:{step}] returncode={proc.returncode} ===\n")
        log_file.write(f"Command: {cmd_display}\n")
        if proc.stdout:
            log_file.write("--- stdout ---\n")
            log_file.write(proc.stdout)
            if not proc.stdout.endswith("\n"):
                log_file.write("\n")
        if proc.stderr:
            log_file.write("--- stderr ---\n")
            log_file.write(proc.stderr)
            if not proc.stderr.endswith("\n"):
                log_file.write("\n")
        log_file.write("\n")

    if proc.returncode != 0:
        raise WorkerExecutionError(
            backend=backend,
            step=step,
            returncode=proc.returncode,
            log_path=log_path,
        )


class ExecutionRunner(ABC):
    """Base interface for running backend worker subcommands (build, benchmark, infer)."""

    @abstractmethod
    def run_step(self, step: WorkerStep, job: JobConfig, out_dir: Path) -> None:
        """Execute a single worker step and store artifacts/logs in out_dir."""

    def run_all(self, job: JobConfig, out_dir: Path) -> None:
        """Execute build, benchmark, and infer sequentially for a single variant."""
        for step in WORKER_STEPS:
            self.run_step(step, job, out_dir)
