"""End-to-end integration test for OpenVINO backend (FP32 vs INT8) via UvVenvRunner."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

from quantbench.config import BenchmarkConfig, JobConfig, QuantizationConfig, ShapeProfile
from quantbench.eval import evaluate_npz_outputs, run_fp32_reference
from quantbench.graph_prep import prepare_onnx_graph
from quantbench.runners import UvVenvRunner
from tests.conftest import SyntheticAssets


def test_openvino_fp32_and_int8_end_to_end(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "runs" / "ov_e2e"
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
    bench_cfg = BenchmarkConfig(warmup_ms=100, iterations=20, batch_size=1)
    shapes = {
        "images": ShapeProfile(
            min=[1, 3, 16, 16],
            opt=[1, 3, 16, 16],
            max=[4, 3, 16, 16],
        )
    }

    runner = UvVenvRunner()
    bench_results: dict[str, dict] = {}

    for precision in ("fp32", "int8"):
        variant_dir = run_dir / f"openvino_{precision}"
        job = JobConfig(
            run_id="ov_e2e",
            backend="openvino",
            precision=precision,
            onnx_path=str(prepared_onnx),
            calibration_npz=str(synthetic_assets.calib_npz),
            validation_npz=str(synthetic_assets.val_npz),
            input_shapes=shapes,
            quantization=quant_cfg,
            benchmark=bench_cfg,
            device="CPU",
            hint="latency",
        )
        runner.run_all(job, variant_dir)

        assert (variant_dir / "model.xml").is_file()
        assert (variant_dir / "model.bin").is_file()
        assert (variant_dir / "worker.log").is_file()

        metrics_path = variant_dir / "benchmark_metrics.json"
        assert metrics_path.is_file()
        b_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        assert b_metrics["backend"] == "openvino"
        assert b_metrics["precision"] == precision
        assert b_metrics["latency_ms"]["p50"] > 0.0
        assert b_metrics["latency_ms"]["mean"] > 0.0
        assert b_metrics["throughput_fps"] > 0.0
        assert b_metrics["artifact_size_mb"] > 0.0
        bench_results[precision] = b_metrics

        outputs_npz = variant_dir / "outputs.npz"
        assert outputs_npz.is_file()
        with zipfile.ZipFile(outputs_npz, "r") as zf:
            for info in zf.infolist():
                assert info.compress_type == zipfile.ZIP_STORED

    fp32_eval = evaluate_npz_outputs(ref_npz, run_dir / "openvino_fp32" / "outputs.npz")["logits"]
    int8_eval = evaluate_npz_outputs(ref_npz, run_dir / "openvino_int8" / "outputs.npz")["logits"]

    # OpenVINO FP32 must match ONNX Runtime FP32 very closely.
    assert fp32_eval.sqnr_mean_db > 80.0
    assert fp32_eval.cosine_sim_mean > 0.99999

    # OpenVINO INT8 must maintain strong accuracy on the synthetic CNN.
    assert int8_eval.sqnr_mean_db > 25.0
    assert int8_eval.cosine_sim_mean > 0.99

    speedup = bench_results["fp32"]["latency_ms"]["p50"] / bench_results["int8"]["latency_ms"]["p50"]
    assert speedup > 0.0
