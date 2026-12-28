"""Unit tests for host environment metadata collection."""

from __future__ import annotations

import subprocess
from unittest.mock import patch

from quantbench.env_info import collect_env_info


def test_collect_env_info_basic_fields() -> None:
    info = collect_env_info()
    assert isinstance(info["os"], str) and info["os"]
    assert isinstance(info["python_version"], str)
    assert isinstance(info["cpu"], str)
    assert info["cpu_logical_cores"] is None or info["cpu_logical_cores"] > 0
    assert info["ram_total_gb"] is None or info["ram_total_gb"] > 0
    assert isinstance(info["gpus"], list)


def test_collect_env_info_parses_nvidia_smi() -> None:
    fake_proc = subprocess.CompletedProcess(
        args=["nvidia-smi"],
        returncode=0,
        stdout="NVIDIA GeForce RTX 4080, 560.94, 16376\n",
        stderr="",
    )
    with (
        patch("quantbench.env_info.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("quantbench.env_info.subprocess.run", return_value=fake_proc),
    ):
        info = collect_env_info()

    assert info["gpus"] == [
        {
            "name": "NVIDIA GeForce RTX 4080",
            "driver_version": "560.94",
            "memory_total_mb": 16376,
        }
    ]
