"""End-to-end GPU test for TensorRT backend via DockerRunner (auto-skipped on CPU CI)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

from quantbench.config import BenchmarkConfig, JobConfig, QuantizationConfig, ShapeProfile
from quantbench.eval import evaluate_npz_outputs, run_fp32_reference
from quantbench.graph_prep import prepare_onnx_graph
from quantbench.runners import DockerRunner
from tests.conftest import SyntheticAssets

_DOCKER_IMAGE = "quantbench-trt:latest"


def _gpu_and_trt_image_available() -> bool:
    if not shutil.which("nvidia-smi") or not shutil.which("docker"):
        return False
    gpu_proc = subprocess.run(
        ["nvidia-smi", "-L"],
        capture_output=True,
        text=True,
        check=False,
    )
    if gpu_proc.returncode != 0 or "GPU " not in gpu_proc.stdout:
        return False
    img_proc = subprocess.run(
        ["docker", "image", "inspect", _DOCKER_IMAGE],
        capture_output=True,
        text=True,
        check=False,
    )
    return img_proc.returncode == 0


pytestmark = pytest.mark.skipif(
    not _gpu_and_trt_image_available(),
    reason=f"Requires NVIDIA GPU and local Docker image '{_DOCKER_IMAGE}'",
)


def test_tensorrt_fp32_and_int8_end_to_end(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "trt_e2e"
    prepared_onnx = run_dir / "prepared_model.onnx"
    prepare_onnx_graph(synthetic_assets.onnx_path, out_path=prepared_onnx, opset_min=17)

    ref_npz = run_dir / "ref_fp32_outputs.npz"
    run_fp32_reference(prepared_onnx, synthetic_assets.val_npz, ref_npz, batch_size=2)

    quant_cfg = QuantizationConfig(
        precisions=["fp32", "int8"],
        calibration_method="minmax",
        num_calibration_samples=8,
        exclude_op_types=["Softmax", "LayerNormalization"],
        exclude_name_patterns=[".*head.*"],
    )
    bench_cfg = BenchmarkConfig(warmup_ms=200, iterations=30, batch_size=1)
    shapes = {
        "images": ShapeProfile(
            min=[1, 3, 16, 16],
            opt=[1, 3, 16, 16],
            max=[4, 3, 16, 16],
        )
    }

    runner = DockerRunner(docker_image=_DOCKER_IMAGE)
    bench_results: dict[str, dict] = {}

    for precision in ("fp32", "int8"):
        variant_dir = run_dir / f"tensorrt_{precision}"
        job = JobConfig(
            run_id="trt_e2e",
            backend="tensorrt",
            precision=precision,
            onnx_path=str(prepared_onnx),
            calibration_npz=str(synthetic_assets.calib_npz),
            validation_npz=str(synthetic_assets.val_npz),
            input_shapes=shapes,
            quantization=quant_cfg,
            benchmark=bench_cfg,
            device="GPU",
            fp16_fallback=True,
        )
        runner.run_all(job, variant_dir)

        assert (variant_dir / "model.engine").is_file()
        assert (variant_dir / "times.json").is_file()
        assert (variant_dir / "worker.log").is_file()
        if precision == "int8":
            assert (variant_dir / "model_qdq.onnx").is_file()

        metrics_path = variant_dir / "benchmark_metrics.json"
        assert metrics_path.is_file()
        b_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert b_metrics["backend"] == "tensorrt"
        assert b_metrics["precision"] == precision
        assert b_metrics["latency_ms"]["p50"] > 0.0
        assert b_metrics["latency_ms"]["p95"] is not None and b_metrics["latency_ms"]["p95"] > 0.0
        assert b_metrics["latency_ms"]["p99"] is not None and b_metrics["latency_ms"]["p99"] > 0.0
        assert b_metrics["throughput_fps"] > 0.0
        assert b_metrics["artifact_size_mb"] > 0.0
        bench_results[precision] = b_metrics

        outputs_npz = variant_dir / "outputs.npz"
        assert outputs_npz.is_file()
        with zipfile.ZipFile(outputs_npz, "r") as zf:
            for info in zf.infolist():
                assert info.compress_type == zipfile.ZIP_STORED

    fp32_eval = evaluate_npz_outputs(ref_npz, run_dir / "tensorrt_fp32" / "outputs.npz")["logits"]
    int8_eval = evaluate_npz_outputs(ref_npz, run_dir / "tensorrt_int8" / "outputs.npz")["logits"]

    assert fp32_eval.sqnr_mean_db > 80.0
    assert fp32_eval.cosine_sim_mean > 0.99999

    assert int8_eval.sqnr_mean_db > 20.0
    assert int8_eval.cosine_sim_mean > 0.99

    speedup = bench_results["fp32"]["latency_ms"]["p50"] / bench_results["int8"]["latency_ms"]["p50"]
    assert speedup > 0.0
