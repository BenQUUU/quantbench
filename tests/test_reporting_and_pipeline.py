"""Unit and end-to-end tests for task plugins, reporter, and full CLI pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner
import yaml

from quantbench.cli import app
from quantbench.eval import run_task_plugin_on_npz
from tests.conftest import SyntheticAssets

runner = CliRunner()


def test_example_classification_plugin(tmp_path: Path) -> None:
    outputs_npz = tmp_path / "outputs.npz"
    logits = np.array(
        [
            [0.1, 0.9, 0.0, -0.2],  # pred 1
            [2.0, 0.1, 0.0, -1.0],  # pred 0
            [0.0, 0.2, 1.5, 0.3],   # pred 2
            [0.0, 0.2, 0.1, 1.1],   # pred 3
        ],
        dtype=np.float32,
    )
    np.savez(outputs_npz, logits=logits)

    labels_json = tmp_path / "labels.json"
    labels_json.write_text(json.dumps({"labels": [1, 0, 2, 0]}), encoding="utf-8")

    metrics = run_task_plugin_on_npz(
        "plugins/example_classification.py:evaluate",
        outputs_npz,
        labels_json,
    )
    assert metrics == {"top1_accuracy": 0.75}


def test_reporter_speedup_warnings_and_cli_report(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "synthetic_report_run"
    (run_dir / "openvino_fp32").mkdir(parents=True)
    (run_dir / "openvino_int8").mkdir(parents=True)

    rng = np.random.default_rng(99)
    ref_logits = rng.normal(0.0, 1.0, size=(6, 4)).astype(np.float32)
    np.savez(run_dir / "ref_fp32_outputs.npz", logits=ref_logits)
    np.savez(run_dir / "openvino_fp32" / "outputs.npz", logits=ref_logits)
    # Heavy noise so SQNR drops below min_sqnr_db=20.0 -> triggers WARN status.
    noisy_logits = ref_logits + rng.normal(0.0, 0.8, size=(6, 4)).astype(np.float32)
    np.savez(run_dir / "openvino_int8" / "outputs.npz", logits=noisy_logits)

    labels = [int(x) for x in np.argmax(ref_logits, axis=-1)]
    labels_path = tmp_path / "val_labels.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")

    for prec, p50, fps, size_mb in (("fp32", 2.50, 400.0, 4.0), ("int8", 1.00, 1000.0, 1.1)):
        (run_dir / f"openvino_{prec}" / "benchmark_metrics.json").write_text(
            json.dumps(
                {
                    "backend": "openvino",
                    "backend_version": "2026.5.1",
                    "device": "Test CPU",
                    "precision": prec,
                    "batch_size": 1,
                    "latency_ms": {
                        "mean": p50,
                        "p50": p50,
                        "p95": None,
                        "p99": None,
                        "min": p50 * 0.9,
                        "max": p50 * 1.2,
                    },
                    "throughput_fps": fps,
                    "artifact_size_mb": size_mb,
                }
            ),
            encoding="utf-8",
        )

    plugin_spec = f"{Path('plugins/example_classification.py').resolve()}:evaluate"
    (run_dir / "run_context.json").write_text(
        json.dumps(
            {
                "run_id": "synthetic_report_run",
                "run_name": "report_unit_test",
                "created_at": "2026-12-28T19:00:00Z",
                "environment": {
                    "os": "TestOS",
                    "python_version": "3.11.9",
                    "cpu": "TestCPU",
                    "cpu_logical_cores": 8,
                    "ram_total_gb": 16.0,
                    "gpus": [],
                },
                "model": {
                    "onnx_path": "tiny.onnx",
                    "opset_version": 17,
                    "inputs": {"images": ["batch", 3, 16, 16]},
                    "outputs": ["logits"],
                    "simplified": False,
                },
                "labels_path": str(labels_path),
                "evaluation": {
                    "min_sqnr_db": 20.0,
                    "min_cosine_sim": 0.99,
                    "task_plugin": plugin_spec,
                },
                "variants": [
                    {"backend": "openvino", "precision": "fp32", "dir_name": "openvino_fp32"},
                    {"backend": "openvino", "precision": "int8", "dir_name": "openvino_int8"},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = runner.invoke(app, ["report", str(run_dir)])
    assert result.exit_code == 0

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["reference_fp32"]["task_metrics"] == {"top1_accuracy": 1.0}

    fp32_var, int8_var = summary["variants"]
    assert fp32_var["status"] == "OK"
    assert fp32_var["speedup_vs_fp32"] == 1.0
    assert int8_var["status"] == "WARN"
    assert int8_var["speedup_vs_fp32"] == 2.5
    assert len(int8_var["warnings"]) >= 1

    md_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "2.50x" in md_text
    assert "WARN" in md_text
    assert "top1_accuracy:" in md_text


def test_cli_full_pipeline_run_openvino(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    labels_path = tmp_path / "val_labels.json"
    labels_path.write_text(json.dumps([0, 1, 2, 3, 0, 1]), encoding="utf-8")

    cfg_path = tmp_path / "full_run.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "run_name": "tiny_cnn_pipeline",
                "model": {
                    "onnx_path": str(synthetic_assets.onnx_path),
                    "opset_min": 17,
                    "simplify": False,
                    "input_shapes": {
                        "images": {
                            "min": [1, 3, 16, 16],
                            "opt": [1, 3, 16, 16],
                            "max": [4, 3, 16, 16],
                        }
                    },
                },
                "data": {
                    "calibration_npz": str(synthetic_assets.calib_npz),
                    "validation_npz": str(synthetic_assets.val_npz),
                    "labels_path": str(labels_path),
                },
                "quantization": {
                    "precisions": ["fp32", "int8"],
                    "calibration_method": "minmax",
                    "num_calibration_samples": 8,
                    "exclude_op_types": ["Softmax"],
                    "exclude_name_patterns": [".*head.*"],
                },
                "benchmark": {
                    "warmup_ms": 100,
                    "iterations": 15,
                    "batch_size": 1,
                },
                "backends": [
                    {
                        "name": "openvino",
                        "enabled": True,
                        "runner": "uv",
                        "device": "CPU",
                        "hint": "latency",
                    },
                    {
                        "name": "tensorrt",
                        "enabled": False,
                        "runner": "docker",
                        "docker_image": "quantbench-trt:latest",
                    },
                ],
                "evaluation": {
                    "min_sqnr_db": 20.0,
                    "min_cosine_sim": 0.99,
                    "task_plugin": "plugins/example_classification.py:evaluate",
                },
            }
        ),
        encoding="utf-8",
    )

    runs_root = tmp_path / "runs"
    result = runner.invoke(
        app,
        ["run", str(cfg_path), "--runs-dir", str(runs_root), "--run-id", "e2e_cli_run"],
    )
    assert result.exit_code == 0, result.output

    created_run = runs_root / "e2e_cli_run"
    assert (created_run / "summary.json").is_file()
    assert (created_run / "report.md").is_file()
    assert (created_run / "config.yaml").is_file()

    summary = json.loads((created_run / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["variants"]) == 2
    assert summary["variants"][0]["status"] == "OK"
    assert summary["variants"][1]["status"] == "OK"
    assert summary["variants"][1]["speedup_vs_fp32"] is not None

    # Verify standalone `quantbench report` regeneration on the produced run directory.
    regen = runner.invoke(app, ["report", str(created_run)])
    assert regen.exit_code == 0, regen.output
