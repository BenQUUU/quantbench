"""Isolated OpenVINO + NNCF worker implementing build, benchmark, and infer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import nncf
from nncf.quantization.advanced_parameters import (
    AdvancedQuantizationParameters,
    AdvancedSmoothQuantParameters,
)
from nncf.quantization.range_estimator import RangeEstimatorParametersSet
import numpy as np
import openvino as ov

# Map common ONNX operator names to OpenVINO IR equivalents for IgnoredScope.
_ONNX_TO_OV_OP_ALIASES: dict[str, list[str]] = {
    "LayerNormalization": ["LayerNormalization", "MVN"],
    "Gemm": ["Gemm", "MatMul"],
}


def _load_job(job_path: Path) -> dict[str, Any]:
    return json.loads(job_path.read_text(encoding="utf-8"))


def _expand_op_types(op_types: list[str]) -> list[str]:
    expanded: list[str] = []
    for op in op_types:
        for alias in _ONNX_TO_OV_OP_ALIASES.get(op, [op]):
            if alias not in expanded:
                expanded.append(alias)
    return expanded


def _build_quantization_options(
    quant_cfg: dict[str, Any],
) -> tuple[nncf.ModelType | None, nncf.IgnoredScope | None, AdvancedQuantizationParameters]:
    op_types = _expand_op_types(quant_cfg.get("exclude_op_types", []))
    patterns = list(quant_cfg.get("exclude_name_patterns", []))
    ignored_scope = (
        nncf.IgnoredScope(types=op_types, patterns=patterns, validate=False)
        if (op_types or patterns)
        else None
    )

    method = quant_cfg.get("calibration_method", "minmax")
    model_type: nncf.ModelType | None = None

    if method == "minmax":
        adv_params = AdvancedQuantizationParameters(
            activations_range_estimator_params=RangeEstimatorParametersSet.MINMAX,
        )
    elif method == "entropy":
        adv_params = AdvancedQuantizationParameters(
            activations_range_estimator_params=RangeEstimatorParametersSet.HISTOGRAM,
        )
    elif method == "percentile":
        adv_params = AdvancedQuantizationParameters(
            activations_range_estimator_params=RangeEstimatorParametersSet.MEAN_QUANTILE,
        )
    elif method == "smoothquant":
        model_type = nncf.ModelType.TRANSFORMER
        adv_params = AdvancedQuantizationParameters(
            smooth_quant_alphas=AdvancedSmoothQuantParameters(convolution=0.5, matmul=0.95),
        )
    else:
        raise ValueError(f"Unsupported calibration_method: {method}")

    return model_type, ignored_scope, adv_params


def cmd_build(job: dict[str, Any], out_dir: Path) -> None:
    core = ov.Core()
    model = core.read_model(job["onnx_path"])
    precision = job["precision"]
    xml_path = out_dir / "model.xml"

    if precision == "fp32":
        ov.save_model(model, xml_path, compress_to_fp16=False)
        return

    if precision == "fp16":
        ov.save_model(model, xml_path, compress_to_fp16=True)
        return

    if precision != "int8":
        raise ValueError(f"Unsupported precision for OpenVINO build: {precision}")

    calib_path = job.get("calibration_npz")
    if not calib_path or not Path(calib_path).is_file():
        raise FileNotFoundError(f"Calibration .npz is required for INT8 build: {calib_path}")

    quant_cfg = job["quantization"]
    max_samples = int(quant_cfg.get("num_calibration_samples", 200))
    input_names = [inp.get_any_name() for inp in model.inputs]

    with np.load(calib_path) as data:
        missing = [name for name in input_names if name not in data.files]
        if missing:
            raise KeyError(f"Calibration .npz is missing required model inputs: {missing}")
        total_available = int(data[input_names[0]].shape[0])
        subset_size = min(max_samples, total_available)
        if subset_size <= 0:
            raise ValueError("Calibration .npz contains 0 samples")
        calib_arrays = {
            name: np.ascontiguousarray(data[name][:subset_size])
            for name in input_names
        }

    dataset = nncf.Dataset(
        range(subset_size),
        lambda idx: {name: arr[idx : idx + 1] for name, arr in calib_arrays.items()},
    )
    model_type, ignored_scope, adv_params = _build_quantization_options(quant_cfg)

    quantized_model = nncf.quantize(
        model,
        dataset,
        subset_size=subset_size,
        model_type=model_type,
        ignored_scope=ignored_scope,
        advanced_parameters=adv_params,
    )
    ov.save_model(quantized_model, xml_path, compress_to_fp16=True)


def _find_benchmark_app() -> str:
    exe_name = "benchmark_app.exe" if os.name == "nt" else "benchmark_app"
    candidate = Path(sys.executable).resolve().parent / exe_name
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("benchmark_app")
    if found:
        return found
    raise FileNotFoundError("benchmark_app executable not found in OpenVINO environment")


def _build_shape_argument(model: ov.Model, job: dict[str, Any], batch_size: int) -> str:
    input_shapes_cfg: dict[str, Any] = job.get("input_shapes") or {}
    val_npz = Path(job["validation_npz"])
    specs: list[str] = []

    with np.load(val_npz) as val_data:
        for inp in model.inputs:
            name = inp.get_any_name()
            pshape = inp.partial_shape
            if name in input_shapes_cfg:
                dims = list(input_shapes_cfg[name]["opt"])
                if dims and pshape.rank.is_static and len(pshape) >= 1 and pshape[0].is_dynamic:
                    dims[0] = batch_size
            elif pshape.is_static:
                dims = [int(d.get_length()) for d in pshape]
            else:
                if name not in val_data.files:
                    raise KeyError(f"Cannot infer dynamic shape for '{name}' from {val_npz}")
                sample_shape = list(val_data[name].shape[1:])
                dims = [batch_size, *sample_shape]

            dims_str = ",".join(str(d) for d in dims)
            specs.append(f"{name}[{dims_str}]")

    return ",".join(specs)


def _parse_latency_line(text: str, label: str) -> float | None:
    match = re.search(rf"{label}:\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|us)", text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    return value / 1000.0 if unit == "us" else value


def _parse_benchmark_results(stdout: str, report_json: Path) -> tuple[dict[str, float | None], float]:
    p50 = _parse_latency_line(stdout, "Median")
    mean = _parse_latency_line(stdout, "Average")
    min_ms = _parse_latency_line(stdout, "Min")
    max_ms = _parse_latency_line(stdout, "Max")

    fps_match = re.search(r"Throughput:\s+([0-9]+(?:\.[0-9]+)?)\s*FPS", stdout)
    fps = float(fps_match.group(1)) if fps_match else None

    if report_json.is_file() and (p50 is None or mean is None or fps is None):
        report = json.loads(report_json.read_text(encoding="utf-8"))
        exec_res = report.get("execution_results", {})
        if p50 is None and "latency (ms)" in exec_res:
            p50 = float(exec_res["latency (ms)"])
        if mean is None and "avg latency" in exec_res:
            mean = float(exec_res["avg latency"])
        if min_ms is None and "min latency" in exec_res:
            min_ms = float(exec_res["min latency"])
        if max_ms is None and "max latency" in exec_res:
            max_ms = float(exec_res["max latency"])
        if fps is None and "throughput" in exec_res:
            fps = float(exec_res["throughput"])

    if p50 is None or mean is None or fps is None:
        raise RuntimeError("Failed to parse latency/throughput from benchmark_app output")

    latency = {
        "mean": round(mean, 6),
        "p50": round(p50, 6),
        "p95": None,
        "p99": None,
        "min": round(min_ms, 6) if min_ms is not None else None,
        "max": round(max_ms, 6) if max_ms is not None else None,
    }
    return latency, round(fps, 2)


def cmd_benchmark(job: dict[str, Any], out_dir: Path) -> None:
    xml_path = out_dir / "model.xml"
    bin_path = out_dir / "model.bin"
    if not xml_path.is_file() or not bin_path.is_file():
        raise FileNotFoundError(f"Built OpenVINO IR not found in {out_dir}")

    core = ov.Core()
    model = core.read_model(xml_path)
    bench_cfg = job["benchmark"]
    batch_size = int(bench_cfg.get("batch_size", 1))
    iterations = int(bench_cfg.get("iterations", 200))
    warmup_ms = int(bench_cfg.get("warmup_ms", 2000))
    device = str(job.get("device", "CPU"))
    hint = str(job.get("hint", "latency"))

    shape_arg = _build_shape_argument(model, job, batch_size)
    benchmark_exe = _find_benchmark_app()

    cmd = [
        benchmark_exe,
        "-m",
        str(xml_path),
        "-d",
        device,
        "-hint",
        hint,
        "-niter",
        str(iterations),
        "-shape",
        shape_arg,
        "-report_type",
        "no_counters",
        "-json_stats",
        "-report_folder",
        str(out_dir),
    ]
    # Enforce true FP32/FP16 execution; otherwise OpenVINO CPU defaults to BF16 on Xeon/EPYC.
    if job["precision"] == "fp32":
        cmd.extend(["-infer_precision", "f32"])
    elif job["precision"] == "fp16":
        cmd.extend(["-infer_precision", "f16"])
    if warmup_ms <= 0:
        cmd.append("-no_warmup")

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    latency_ms, throughput_fps = _parse_benchmark_results(
        proc.stdout,
        out_dir / "benchmark_report.json",
    )
    artifact_bytes = xml_path.stat().st_size + bin_path.stat().st_size

    try:
        device_full_name = str(core.get_property(device, "FULL_DEVICE_NAME"))
    except Exception:
        device_full_name = device

    metrics = {
        "backend": "openvino",
        "backend_version": ov.__version__.split("-")[0],
        "device": device_full_name,
        "precision": job["precision"],
        "batch_size": batch_size,
        "latency_ms": latency_ms,
        "throughput_fps": throughput_fps,
        "artifact_size_mb": round(artifact_bytes / (1024 * 1024), 4),
    }
    (out_dir / "benchmark_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )


def cmd_infer(job: dict[str, Any], out_dir: Path) -> None:
    xml_path = out_dir / "model.xml"
    if not xml_path.is_file():
        raise FileNotFoundError(f"OpenVINO model.xml not found: {xml_path}")

    core = ov.Core()
    model = core.read_model(xml_path)
    device = str(job.get("device", "CPU"))
    compile_props: dict[str, Any] = {}
    if job["precision"] == "fp32":
        compile_props["INFERENCE_PRECISION_HINT"] = "f32"
    elif job["precision"] == "fp16":
        compile_props["INFERENCE_PRECISION_HINT"] = "f16"
    compiled = core.compile_model(model, device, compile_props)
    infer_request = compiled.create_infer_request()

    input_names = [inp.get_any_name() for inp in model.inputs]
    output_ports = list(compiled.outputs)
    output_names = [port.get_any_name() for port in output_ports]

    requested_batch = int(job["benchmark"].get("batch_size", 1))
    first_pshape = model.inputs[0].partial_shape
    if first_pshape.rank.is_static and len(first_pshape) >= 1 and first_pshape[0].is_static:
        step_batch = int(first_pshape[0].get_length())
    else:
        step_batch = requested_batch

    output_batches: dict[str, list[np.ndarray]] = {name: [] for name in output_names}

    with np.load(job["validation_npz"]) as val_data:
        missing = [name for name in input_names if name not in val_data.files]
        if missing:
            raise KeyError(f"Validation .npz is missing required model inputs: {missing}")

        inputs = {name: val_data[name] for name in input_names}
        num_samples = int(inputs[input_names[0]].shape[0])

        for start in range(0, num_samples, step_batch):
            end = min(start + step_batch, num_samples)
            actual = end - start
            feed: dict[str, np.ndarray] = {}
            for name, arr in inputs.items():
                chunk = np.ascontiguousarray(arr[start:end])
                # Pad final partial batch only when the model enforces a fixed static batch > 1.
                if actual < step_batch and first_pshape[0].is_static:
                    pad_shape = (step_batch - actual, *chunk.shape[1:])
                    chunk = np.concatenate([chunk, np.zeros(pad_shape, dtype=chunk.dtype)], axis=0)
                feed[name] = chunk

            res = infer_request.infer(feed)
            for port, out_name in zip(output_ports, output_names, strict=True):
                out_arr = np.array(res[port], copy=True)[:actual]
                output_batches[out_name].append(out_arr)

    merged = {
        name: np.concatenate(chunks, axis=0)
        for name, chunks in output_batches.items()
    }
    np.savez(out_dir / "outputs.npz", **merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantBench OpenVINO worker")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for sub_name in ("build", "benchmark", "infer"):
        sub = subparsers.add_parser(sub_name)
        sub.add_argument("--job", type=Path, required=True, help="Path to job.json")
        sub.add_argument("--out-dir", type=Path, required=True, help="Output directory")

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    job = _load_job(args.job)

    if args.command == "build":
        cmd_build(job, args.out_dir)
    elif args.command == "benchmark":
        cmd_benchmark(job, args.out_dir)
    elif args.command == "infer":
        cmd_infer(job, args.out_dir)


if __name__ == "__main__":
    main()
