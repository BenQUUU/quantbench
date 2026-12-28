"""End-to-end orchestration pipeline: prep -> ref_fp32 -> backends -> eval -> report."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

from quantbench.config import BackendConfig, JobConfig, load_config
from quantbench.env_info import collect_env_info
from quantbench.eval.plugin_loader import load_task_plugin
from quantbench.eval.reference import run_fp32_reference
from quantbench.graph_prep import prepare_onnx_graph
from quantbench.reporting.reporter import generate_report
from quantbench.runners import DockerRunner, ExecutionRunner, UvVenvRunner


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_")
    return slug or "run"


def _resolve_plugin_spec(plugin_spec: str | None) -> str | None:
    if plugin_spec is None:
        return None
    module_path_str, _, func_name = plugin_spec.rpartition(":")
    resolved_script = Path(module_path_str).resolve()
    resolved_spec = f"{resolved_script}:{func_name}"
    # Validate early before running expensive quantization and benchmarks.
    load_task_plugin(resolved_spec)
    return resolved_spec


def _create_runner(backend_cfg: BackendConfig) -> ExecutionRunner:
    if backend_cfg.runner == "uv":
        return UvVenvRunner()
    if backend_cfg.runner == "docker":
        return DockerRunner(docker_image=backend_cfg.docker_image or "")
    raise ValueError(f"Unsupported runner type: {backend_cfg.runner}")


def run_pipeline(
    config_path: Path,
    *,
    runs_root: Path = Path("runs"),
    run_id: str | None = None,
    progress_callback: Callable[[str], None] | None = None,
) -> Path:
    """Execute the full QuantBench workflow and return the created run directory."""
    notify = progress_callback or (lambda _msg: None)

    cfg = load_config(config_path, check_files=True)
    enabled_backends = [b for b in cfg.backends if b.enabled]
    if not enabled_backends:
        raise ValueError("No enabled backends found in configuration")

    resolved_plugin = _resolve_plugin_spec(cfg.evaluation.task_plugin)

    now_utc = datetime.now(timezone.utc)
    actual_run_id = run_id or f"{now_utc.strftime('%Y%m%d_%H%M%S')}_{_slugify(cfg.run_name)}"
    run_dir = (runs_root / actual_run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(config_path, run_dir / "config.yaml")

    notify(f"Preparing ONNX graph from {cfg.model.onnx_path}...")
    prepared_onnx = run_dir / "prepared_model.onnx"
    graph_info = prepare_onnx_graph(
        cfg.model.onnx_path.resolve(),
        out_path=prepared_onnx,
        opset_min=cfg.model.opset_min,
        simplify=cfg.model.simplify,
    )
    unknown_inputs = set(cfg.model.input_shapes) - set(graph_info.inputs)
    if unknown_inputs:
        raise ValueError(
            f"model.input_shapes defines unknown ONNX inputs {sorted(unknown_inputs)}. "
            f"Graph inputs: {sorted(graph_info.inputs)}"
        )

    variants_plan = [
        {
            "backend": b.name,
            "precision": precision,
            "dir_name": f"{b.name}_{precision}",
        }
        for b in enabled_backends
        for precision in cfg.quantization.precisions
    ]

    run_context = {
        "run_id": actual_run_id,
        "run_name": cfg.run_name,
        "created_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": collect_env_info(),
        "model": {
            "onnx_path": str(cfg.model.onnx_path),
            "opset_version": graph_info.opset_version,
            "inputs": graph_info.inputs,
            "outputs": graph_info.outputs,
            "simplified": graph_info.simplified,
        },
        "labels_path": (
            str(cfg.data.labels_path.resolve()) if cfg.data.labels_path is not None else None
        ),
        "evaluation": {
            "min_sqnr_db": cfg.evaluation.min_sqnr_db,
            "min_cosine_sim": cfg.evaluation.min_cosine_sim,
            "task_plugin": resolved_plugin,
        },
        "variants": variants_plan,
    }
    (run_dir / "run_context.json").write_text(
        json.dumps(run_context, indent=2),
        encoding="utf-8",
    )

    notify("Running ONNX Runtime FP32 reference inference...")
    ref_npz = run_dir / "ref_fp32_outputs.npz"
    run_fp32_reference(
        prepared_onnx,
        cfg.data.validation_npz.resolve(),
        ref_npz,
        batch_size=cfg.benchmark.batch_size,
    )

    resolved_val = str(cfg.data.validation_npz.resolve())
    resolved_calib = (
        str(cfg.data.calibration_npz.resolve())
        if cfg.data.calibration_npz is not None
        else None
    )

    for backend_cfg in enabled_backends:
        runner = _create_runner(backend_cfg)
        for precision in cfg.quantization.precisions:
            variant_dir = run_dir / f"{backend_cfg.name}_{precision}"
            notify(f"Running backend={backend_cfg.name} precision={precision}...")
            job = JobConfig(
                run_id=actual_run_id,
                backend=backend_cfg.name,
                precision=precision,
                onnx_path=str(prepared_onnx),
                calibration_npz=resolved_calib,
                validation_npz=resolved_val,
                input_shapes=cfg.model.input_shapes,
                quantization=cfg.quantization,
                benchmark=cfg.benchmark,
                device=backend_cfg.device,
                hint=backend_cfg.hint,
                fp16_fallback=backend_cfg.fp16_fallback,
            )
            runner.run_all(job, variant_dir)

    notify("Evaluating outputs and generating reports...")
    generate_report(run_dir)
    return run_dir
