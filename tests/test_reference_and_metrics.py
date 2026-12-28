"""Unit tests for ONNX Runtime FP32 reference generation and per-sample tensor metrics."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pytest

from quantbench.eval import compute_tensor_metrics, evaluate_npz_outputs, run_fp32_reference
from tests.conftest import SyntheticAssets


def test_run_fp32_reference_and_uncompressed_npz(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    ref_npz = tmp_path / "ref_fp32_outputs.npz"
    shapes = run_fp32_reference(
        synthetic_assets.onnx_path,
        synthetic_assets.val_npz,
        ref_npz,
        batch_size=2,
    )
    assert shapes == {"logits": (6, 4)}
    assert ref_npz.is_file()

    # Verify uncompressed storage (ZIP_STORED) per Section 4.2 of the specification.
    with zipfile.ZipFile(ref_npz, "r") as zf:
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED


def test_tensor_metrics_detects_worst_outlier_sample(
    synthetic_assets: SyntheticAssets,
    tmp_path: Path,
) -> None:
    ref_npz = tmp_path / "ref.npz"
    quant_npz = tmp_path / "quant.npz"
    run_fp32_reference(synthetic_assets.onnx_path, synthetic_assets.val_npz, ref_npz, batch_size=3)

    with np.load(ref_npz) as ref_data:
        logits_ref = ref_data["logits"]

    rng = np.random.default_rng(7)
    logits_quant = logits_ref + rng.normal(0.0, 1e-3, size=logits_ref.shape).astype(np.float32)
    # Inject a heavy quantization outlier into sample index 4.
    logits_quant[4] = -logits_ref[4] * 3.0 + 2.5
    np.savez(quant_npz, logits=logits_quant)

    metrics = evaluate_npz_outputs(ref_npz, quant_npz)["logits"]

    assert metrics.worst_sqnr_sample_idx == 4
    assert metrics.worst_cosine_sample_idx == 4
    assert metrics.sqnr_min_db < metrics.sqnr_mean_db
    assert metrics.cosine_sim_min < metrics.cosine_sim_mean
    assert metrics.max_abs_err > metrics.mean_abs_err > 0.0


def test_compute_tensor_metrics_shape_mismatch() -> None:
    a = np.ones((4, 8), dtype=np.float32)
    b = np.ones((4, 9), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_tensor_metrics(a, b)
