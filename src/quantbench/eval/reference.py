"""Reference FP32 inference runner backed by ONNX Runtime CPUExecutionProvider."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort


def run_fp32_reference(
    onnx_path: Path,
    validation_npz: Path,
    out_npz: Path,
    *,
    batch_size: int = 1,
) -> dict[str, tuple[int, ...]]:
    """Run FP32 ONNX Runtime inference on validation_npz and save uncompressed outputs."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not onnx_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_path}")
    if not validation_npz.is_file():
        raise FileNotFoundError(f"Validation .npz not found: {validation_npz}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_names = [inp.name for inp in session.get_inputs()]
    output_names = [out.name for out in session.get_outputs()]

    output_batches: dict[str, list[np.ndarray]] = {name: [] for name in output_names}

    with np.load(validation_npz) as data:
        missing = [name for name in input_names if name not in data.files]
        if missing:
            raise KeyError(
                f"Validation .npz is missing required ONNX inputs: {missing}. "
                f"Available keys: {data.files}"
            )

        inputs = {name: data[name] for name in input_names}
        sample_counts = {name: arr.shape[0] for name, arr in inputs.items() if arr.ndim >= 1}
        if len(sample_counts) != len(input_names):
            raise ValueError("All input arrays in validation .npz must have at least 1 dimension")
        if len(set(sample_counts.values())) != 1:
            raise ValueError(f"Mismatched sample counts across inputs: {sample_counts}")

        num_samples = next(iter(sample_counts.values()))
        if num_samples <= 0:
            raise ValueError("Validation .npz contains 0 samples")

        for start in range(0, num_samples, batch_size):
            end = min(start + batch_size, num_samples)
            feed = {
                name: np.ascontiguousarray(arr[start:end])
                for name, arr in inputs.items()
            }
            batch_outputs = session.run(output_names, feed)
            for name, out_arr in zip(output_names, batch_outputs, strict=True):
                output_batches[name].append(np.asarray(out_arr))

    merged = {
        name: np.concatenate(chunks, axis=0)
        for name, chunks in output_batches.items()
    }
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    # Use uncompressed savez to avoid deflate CPU bottlenecks on large float tensors.
    np.savez(out_npz, **merged)

    return {name: arr.shape for name, arr in merged.items()}
