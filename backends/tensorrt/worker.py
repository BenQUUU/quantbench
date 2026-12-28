"""Isolated TensorRT + NVIDIA ModelOpt worker implementing build, benchmark, and infer."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import onnx
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner
import tensorrt as trt


def _load_job(job_path: Path) -> dict[str, Any]:
    return json.loads(job_path.read_text(encoding="utf-8"))


def _find_trtexec() -> str:
    found = shutil.which("trtexec")
    if found:
        return found
    fallback = Path("/usr/src/tensorrt/bin/trtexec")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("trtexec binary not found on PATH or /usr/src/tensorrt/bin/trtexec")


def _extract_onnx_inputs(onnx_path: Path) -> list[tuple[str, list[int | None]]]:
    """Return non-initializer ONNX inputs and their static/dynamic dimensions."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    initializers = {init.name for init in model.graph.initializer}
    inputs: list[tuple[str, list[int | None]]] = []
    for inp in model.graph.input:
        if inp.name in initializers:
            continue
        dims: list[int | None] = []
        tensor_type = inp.type.tensor_type
        if tensor_type.HasField("shape"):
            for dim in tensor_type.shape.dim:
                if dim.HasField("dim_value") and dim.dim_value > 0:
                    dims.append(int(dim.dim_value))
                else:
                    dims.append(None)
        inputs.append((inp.name, dims))
    return inputs


def _format_trt_shapes(mapping: dict[str, list[int]]) -> str:
    return ",".join(f"{name}:{'x'.join(str(d) for d in dims)}" for name, dims in mapping.items())


def _resolve_shape_profiles(
    onnx_path: Path,
    job: dict[str, Any],
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, list[int]], bool]:
    """Resolve min, opt, max shapes and whether the ONNX graph has dynamic inputs."""
    onnx_inputs = _extract_onnx_inputs(onnx_path)
    has_dynamic = any(any(d is None for d in dims) for _, dims in onnx_inputs)
    cfg_shapes: dict[str, Any] = job.get("input_shapes") or {}
    batch_size = int(job["benchmark"].get("batch_size", 1))

    min_map: dict[str, list[int]] = {}
    opt_map: dict[str, list[int]] = {}
    max_map: dict[str, list[int]] = {}

    with np.load(job["validation_npz"]) as val_data:
        for name, dims in onnx_inputs:
            if name in cfg_shapes:
                min_dims = [int(x) for x in cfg_shapes[name]["min"]]
                opt_dims = [int(x) for x in cfg_shapes[name]["opt"]]
                max_dims = [int(x) for x in cfg_shapes[name]["max"]]
                # Ensure opt/max profile accommodates benchmark.batch_size on dynamic batch axis.
                if dims and dims[0] is None:
                    opt_dims[0] = max(min_dims[0], batch_size)
                    max_dims[0] = max(max_dims[0], opt_dims[0])
            elif all(d is not None for d in dims):
                static_dims = [int(d) for d in dims if d is not None]
                min_dims = list(static_dims)
                opt_dims = list(static_dims)
                max_dims = list(static_dims)
            else:
                if name not in val_data.files:
                    raise KeyError(f"Missing input '{name}' in validation_npz to infer shapes")
                sample_tail = [int(x) for x in val_data[name].shape[1:]]
                min_dims = [1, *sample_tail]
                opt_dims = [batch_size, *sample_tail]
                max_dims = [max(batch_size, 1), *sample_tail]

            min_map[name] = min_dims
            opt_map[name] = opt_dims
            max_map[name] = max_dims

    return min_map, opt_map, max_map, has_dynamic


def _match_excluded_nodes(onnx_path: Path, patterns: list[str]) -> list[str]:
    if not patterns:
        return []
    compiled = [re.compile(pat) for pat in patterns]
    model = onnx.load(str(onnx_path), load_external_data=False)
    matched: list[str] = []
    for node in model.graph.node:
        if node.name and any(rx.search(node.name) for rx in compiled):
            matched.append(node.name)
    return matched


def _map_modelopt_calib_method(method: str) -> str:
    if method == "minmax":
        return "max"
    if method == "entropy":
        return "entropy"
    if method in ("percentile", "smoothquant"):
        sys.stdout.write(
            f"[quantbench-trt] Note: mapping calibration_method='{method}' "
            "to 'entropy' for ModelOpt ONNX INT8.\n"
        )
        return "entropy"
    raise ValueError(f"Unsupported calibration_method: {method}")


def _patch_modelopt_compat() -> None:
    """Apply TensorRT 8.x EXPLICIT_BATCH and onnxmltools>=1.13 compatibility shims."""
    if "onnxmltools.utils.float16_converter" not in sys.modules:
        try:
            import onnxmltools.utils.float16_converter  # noqa: F401
        except ModuleNotFoundError:
            from onnxconverter_common import float16 as _oc_fp16

            sys.modules["onnxmltools.utils.float16_converter"] = _oc_fp16

    major = int(str(trt.__version__).split(".")[0])
    if major >= 10 or not hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        return

    import ctypes
    from modelopt.onnx.quantization import trt_utils

    def _get_custom_layers_trt8(onnx_path: str, trt_plugins: str | None) -> list[str]:
        if trt_plugins is not None:
            for plugin in trt_plugins.split(";"):
                ctypes.CDLL(plugin)
        trt_logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(trt_logger, "")
        builder = trt.Builder(trt_logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(flags)
        parser = trt.OnnxParser(network, trt_logger)
        with open(onnx_path, "rb") as model_f:
            if not parser.parse(model_f.read()):
                errors = "".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"Failed to parse ONNX file: {errors}")
        return [
            network.get_layer(idx).name
            for idx in range(network.num_layers)
            if "PLUGIN" in str(network.get_layer(idx).type)
        ]

    trt_utils.get_custom_layers = _get_custom_layers_trt8


def _quantize_to_qdq_onnx(source_onnx: Path, qdq_onnx: Path, job: dict[str, Any]) -> None:
    _patch_modelopt_compat()
    from modelopt.onnx.quantization import quantize as modelopt_quantize

    calib_path = job.get("calibration_npz")
    if not calib_path or not Path(calib_path).is_file():
        raise FileNotFoundError(f"Calibration .npz is required for INT8 build: {calib_path}")

    quant_cfg = job["quantization"]
    max_samples = int(quant_cfg.get("num_calibration_samples", 200))
    onnx_inputs = _extract_onnx_inputs(source_onnx)
    input_names = [name for name, _ in onnx_inputs]

    with np.load(calib_path) as data:
        missing = [name for name in input_names if name not in data.files]
        if missing:
            raise KeyError(f"Calibration .npz is missing required ONNX inputs: {missing}")
        total = int(data[input_names[0]].shape[0])
        subset = min(max_samples, total)
        if subset <= 0:
            raise ValueError("Calibration .npz contains 0 samples")
        calib_data: dict[str, np.ndarray] = {
            name: np.ascontiguousarray(data[name][:subset])
            for name in input_names
        }

    calib_method = _map_modelopt_calib_method(quant_cfg.get("calibration_method", "minmax"))
    excluded_nodes = _match_excluded_nodes(
        source_onnx,
        list(quant_cfg.get("exclude_name_patterns", [])),
    )
    excluded_ops = list(quant_cfg.get("exclude_op_types", []))

    kwargs: dict[str, Any] = {
        "onnx_path": str(source_onnx),
        "quantize_mode": "int8",
        "calibration_data": calib_data,
        "calibration_method": calib_method,
        "output_path": str(qdq_onnx),
    }
    sig = inspect.signature(modelopt_quantize)
    if excluded_nodes and "nodes_to_exclude" in sig.parameters:
        kwargs["nodes_to_exclude"] = excluded_nodes
    if excluded_ops and "op_types_to_exclude" in sig.parameters:
        kwargs["op_types_to_exclude"] = excluded_ops

    modelopt_quantize(**kwargs)
    if not qdq_onnx.is_file():
        raise RuntimeError(f"ModelOpt did not produce expected Q/DQ ONNX at {qdq_onnx}")


def _run_trtexec(cmd: list[str]) -> None:
    sys.stdout.write(f"[quantbench-trt] Executing: {' '.join(cmd)}\n")
    sys.stdout.flush()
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


def cmd_build(job: dict[str, Any], out_dir: Path) -> None:
    source_onnx = Path(job["onnx_path"])
    precision = job["precision"]
    engine_path = out_dir / "model.engine"
    trtexec_bin = _find_trtexec()

    min_map, opt_map, max_map, has_dynamic = _resolve_shape_profiles(source_onnx, job)

    if precision == "int8":
        qdq_onnx = out_dir / "model_qdq.onnx"
        _quantize_to_qdq_onnx(source_onnx, qdq_onnx, job)
        onnx_for_engine = qdq_onnx
    elif precision in ("fp32", "fp16"):
        onnx_for_engine = source_onnx
    else:
        raise ValueError(f"Unsupported precision for TensorRT build: {precision}")

    cmd = [
        trtexec_bin,
        f"--onnx={onnx_for_engine}",
        f"--saveEngine={engine_path}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd.append("--int8")
        if job.get("fp16_fallback", True):
            cmd.append("--fp16")

    if has_dynamic:
        cmd.extend(
            [
                f"--minShapes={_format_trt_shapes(min_map)}",
                f"--optShapes={_format_trt_shapes(opt_map)}",
                f"--maxShapes={_format_trt_shapes(max_map)}",
            ]
        )

    _run_trtexec(cmd)
    if not engine_path.is_file():
        raise RuntimeError(f"trtexec completed without creating {engine_path}")


def _detect_gpu_name() -> str:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        proc = subprocess.run(
            [nvidia_smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    return "NVIDIA GPU"


def cmd_benchmark(job: dict[str, Any], out_dir: Path) -> None:
    engine_path = out_dir / "model.engine"
    if not engine_path.is_file():
        raise FileNotFoundError(f"Built TensorRT engine not found: {engine_path}")

    source_onnx = Path(job["onnx_path"])
    _, opt_map, _, has_dynamic = _resolve_shape_profiles(source_onnx, job)

    bench_cfg = job["benchmark"]
    warmup_ms = int(bench_cfg.get("warmup_ms", 2000))
    iterations = int(bench_cfg.get("iterations", 200))
    batch_size = int(bench_cfg.get("batch_size", 1))
    times_json = out_dir / "times.json"

    cmd = [
        _find_trtexec(),
        f"--loadEngine={engine_path}",
        f"--warmUp={warmup_ms}",
        f"--iterations={iterations}",
        "--duration=0",
        f"--exportTimes={times_json}",
    ]
    if has_dynamic:
        cmd.append(f"--shapes={_format_trt_shapes(opt_map)}")

    _run_trtexec(cmd)

    if not times_json.is_file():
        raise RuntimeError(f"trtexec did not export timing trace to {times_json}")

    raw_entries = json.loads(times_json.read_text(encoding="utf-8"))
    if not isinstance(raw_entries, list) or not raw_entries:
        raise RuntimeError(f"Empty or invalid timing trace in {times_json}")

    times_ms: list[float] = []
    for entry in raw_entries:
        if "computeMs" in entry:
            times_ms.append(float(entry["computeMs"]))
        elif "latencyMs" in entry:
            times_ms.append(float(entry["latencyMs"]))
        elif "endToEndMs" in entry:
            times_ms.append(float(entry["endToEndMs"]))

    if not times_ms:
        raise RuntimeError(f"No computeMs/latencyMs keys found in {times_json}")

    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    throughput_fps = (batch_size * 1000.0 / mean_ms) if mean_ms > 0 else 0.0

    metrics = {
        "backend": "tensorrt",
        "backend_version": str(trt.__version__),
        "device": _detect_gpu_name(),
        "precision": job["precision"],
        "batch_size": batch_size,
        "latency_ms": {
            "mean": round(mean_ms, 6),
            "p50": round(float(np.percentile(arr, 50)), 6),
            "p95": round(float(np.percentile(arr, 95)), 6),
            "p99": round(float(np.percentile(arr, 99)), 6),
            "min": round(float(np.min(arr)), 6),
            "max": round(float(np.max(arr)), 6),
        },
        "throughput_fps": round(throughput_fps, 2),
        "artifact_size_mb": round(engine_path.stat().st_size / (1024 * 1024), 4),
    }
    (out_dir / "benchmark_metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )


def cmd_infer(job: dict[str, Any], out_dir: Path) -> None:
    engine_path = out_dir / "model.engine"
    if not engine_path.is_file():
        raise FileNotFoundError(f"TensorRT engine not found: {engine_path}")

    source_onnx = Path(job["onnx_path"])
    min_map, _, max_map, has_dynamic = _resolve_shape_profiles(source_onnx, job)
    onnx_inputs = _extract_onnx_inputs(source_onnx)
    input_names = [name for name, _ in onnx_inputs]

    requested_batch = int(job["benchmark"].get("batch_size", 1))
    first_name, first_dims = onnx_inputs[0]
    if first_dims and first_dims[0] is not None:
        step_batch = int(first_dims[0])
        min_batch = step_batch
    else:
        min_batch = min_map[first_name][0]
        max_batch = max_map[first_name][0]
        step_batch = min(max(requested_batch, min_batch), max_batch)

    load_engine = EngineFromBytes(BytesFromPath(str(engine_path)))
    output_batches: dict[str, list[np.ndarray]] = {}

    with np.load(job["validation_npz"]) as val_data, TrtRunner(load_engine) as runner:
        missing = [name for name in input_names if name not in val_data.files]
        if missing:
            raise KeyError(f"Validation .npz is missing required ONNX inputs: {missing}")

        inputs = {name: val_data[name] for name in input_names}
        num_samples = int(inputs[first_name].shape[0])

        for start in range(0, num_samples, step_batch):
            end = min(start + step_batch, num_samples)
            actual = end - start
            feed: dict[str, np.ndarray] = {}
            for name, arr in inputs.items():
                chunk = np.ascontiguousarray(arr[start:end])
                # Pad partial tail batch if below engine's minimum profile batch size or static batch.
                if actual < min_batch or (not has_dynamic and actual < step_batch):
                    target_b = step_batch if not has_dynamic else min_batch
                    pad_shape = (target_b - actual, *chunk.shape[1:])
                    chunk = np.concatenate([chunk, np.zeros(pad_shape, dtype=chunk.dtype)], axis=0)
                feed[name] = chunk

            outputs = runner.infer(feed_dict=feed, copy_outputs_to_host=True)
            for out_name, out_arr in outputs.items():
                output_batches.setdefault(out_name, []).append(
                    np.array(out_arr, copy=True)[:actual]
                )

    merged = {
        name: np.concatenate(chunks, axis=0)
        for name, chunks in output_batches.items()
    }
    np.savez(out_dir / "outputs.npz", **merged)


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantBench TensorRT worker")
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
