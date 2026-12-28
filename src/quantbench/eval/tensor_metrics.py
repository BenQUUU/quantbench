"""Per-sample tensor error metrics (SQNR, Cosine Similarity, Max/Mean Abs Error)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict


class OutputTensorMetrics(BaseModel):
    """Aggregated per-sample comparison metrics for a single network output tensor."""

    model_config = ConfigDict(extra="forbid")

    sqnr_mean_db: float
    sqnr_min_db: float
    worst_sqnr_sample_idx: int
    cosine_sim_mean: float
    cosine_sim_min: float
    worst_cosine_sample_idx: int
    max_abs_err: float
    mean_abs_err: float


def compute_tensor_metrics(
    ref: np.ndarray,
    quant: np.ndarray,
    *,
    eps: float = 1e-12,
) -> OutputTensorMetrics:
    """Compute per-sample SQNR and Cosine Similarity along axis 0 plus global abs errors."""
    if ref.shape != quant.shape:
        raise ValueError(f"Output shape mismatch: ref={ref.shape} vs quant={quant.shape}")
    if ref.ndim < 1 or ref.shape[0] <= 0:
        raise ValueError(f"Expected non-empty batch tensor with ndim >= 1, got shape {ref.shape}")

    num_samples = ref.shape[0]
    ref_2d = np.asarray(ref, dtype=np.float64).reshape(num_samples, -1)
    quant_2d = np.asarray(quant, dtype=np.float64).reshape(num_samples, -1)
    diff_2d = ref_2d - quant_2d

    signal_power = np.sum(ref_2d * ref_2d, axis=1)
    noise_power = np.sum(diff_2d * diff_2d, axis=1)
    sqnr_per_sample = 10.0 * np.log10(np.maximum(signal_power, eps) / (noise_power + eps))

    dot = np.sum(ref_2d * quant_2d, axis=1)
    denom = np.linalg.norm(ref_2d, axis=1) * np.linalg.norm(quant_2d, axis=1) + eps
    cosine_per_sample = np.clip(dot / denom, -1.0, 1.0)

    abs_diff = np.abs(diff_2d)

    return OutputTensorMetrics(
        sqnr_mean_db=float(np.mean(sqnr_per_sample)),
        sqnr_min_db=float(np.min(sqnr_per_sample)),
        worst_sqnr_sample_idx=int(np.argmin(sqnr_per_sample)),
        cosine_sim_mean=float(np.mean(cosine_per_sample)),
        cosine_sim_min=float(np.min(cosine_per_sample)),
        worst_cosine_sample_idx=int(np.argmin(cosine_per_sample)),
        max_abs_err=float(np.max(abs_diff)),
        mean_abs_err=float(np.mean(abs_diff)),
    )


def evaluate_npz_outputs(
    ref_npz: Path,
    quant_npz: Path,
    *,
    eps: float = 1e-12,
) -> dict[str, OutputTensorMetrics]:
    """Compare each output tensor in quant_npz against ref_npz one tensor at a time."""
    if not ref_npz.is_file():
        raise FileNotFoundError(f"Reference outputs not found: {ref_npz}")
    if not quant_npz.is_file():
        raise FileNotFoundError(f"Quantized outputs not found: {quant_npz}")

    results: dict[str, OutputTensorMetrics] = {}
    with np.load(ref_npz) as ref_data, np.load(quant_npz) as quant_data:
        missing = [key for key in ref_data.files if key not in quant_data.files]
        if missing:
            raise KeyError(
                f"Quantized outputs .npz is missing keys {missing}. "
                f"Available keys: {quant_data.files}"
            )
        for key in ref_data.files:
            results[key] = compute_tensor_metrics(ref_data[key], quant_data[key], eps=eps)

    return results
