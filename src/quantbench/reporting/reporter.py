"""Aggregate benchmark and evaluation results into summary.json and report.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from quantbench.eval.plugin_loader import run_task_plugin_on_npz
from quantbench.eval.tensor_metrics import OutputTensorMetrics, evaluate_npz_outputs

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _aggregate_output_metrics(
    per_output: dict[str, OutputTensorMetrics],
) -> dict[str, float]:
    sqnr_means = [m.sqnr_mean_db for m in per_output.values()]
    sqnr_mins = [m.sqnr_min_db for m in per_output.values()]
    cos_means = [m.cosine_sim_mean for m in per_output.values()]
    cos_mins = [m.cosine_sim_min for m in per_output.values()]
    max_errs = [m.max_abs_err for m in per_output.values()]
    return {
        "sqnr_mean_db": round(sum(sqnr_means) / len(sqnr_means), 4),
        "sqnr_min_db": round(min(sqnr_mins), 4),
        "cosine_sim_mean": round(sum(cos_means) / len(cos_means), 6),
        "cosine_sim_min": round(min(cos_mins), 6),
        "max_abs_err": round(max(max_errs), 6),
    }


def _format_task_metrics_cell(
    task_metrics: dict[str, float] | None,
    task_deltas: dict[str, float] | None,
) -> str:
    if not task_metrics:
        return "-"
    parts: list[str] = []
    for key, val in task_metrics.items():
        if task_deltas and key in task_deltas:
            parts.append(f"{key}: {val:.4f} ({task_deltas[key]:+.4f})")
        else:
            parts.append(f"{key}: {val:.4f}")
    return ", ".join(parts)


def generate_report(run_dir: Path) -> tuple[Path, Path]:
    """Evaluate outputs in an existing run directory and write summary.json + report.md."""
    resolved_run = run_dir.resolve()
    context_path = resolved_run / "run_context.json"
    if not context_path.is_file():
        raise FileNotFoundError(f"Missing run_context.json in run directory: {resolved_run}")

    context = json.loads(context_path.read_text(encoding="utf-8"))
    ref_npz = resolved_run / "ref_fp32_outputs.npz"
    if not ref_npz.is_file():
        raise FileNotFoundError(f"Missing reference FP32 outputs: {ref_npz}")

    eval_cfg: dict[str, Any] = context["evaluation"]
    min_sqnr_db = float(eval_cfg["min_sqnr_db"])
    min_cosine_sim = float(eval_cfg["min_cosine_sim"])
    task_plugin: str | None = eval_cfg.get("task_plugin")
    labels_raw: str | None = context.get("labels_path")
    labels_path = Path(labels_raw) if labels_raw else None

    ref_task_metrics: dict[str, float] | None = None
    if task_plugin:
        ref_task_metrics = run_task_plugin_on_npz(task_plugin, ref_npz, labels_path)

    # First pass: read benchmark metrics to capture each backend's native FP32 p50 baseline.
    fp32_baseline_p50: dict[str, float] = {}
    raw_variants: list[tuple[dict[str, Any], Path, dict[str, Any]]] = []

    for item in context["variants"]:
        variant_dir = resolved_run / item["dir_name"]
        bench_path = variant_dir / "benchmark_metrics.json"
        if not bench_path.is_file():
            raise FileNotFoundError(f"Missing benchmark_metrics.json in {variant_dir}")
        bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        if item["precision"] == "fp32":
            p50 = float(bench_data["latency_ms"]["p50"])
            if p50 > 0:
                fp32_baseline_p50[item["backend"]] = p50
        raw_variants.append((item, variant_dir, bench_data))

    # Second pass: evaluate one outputs.npz at a time against ref_fp32_outputs.npz.
    variants_summary: list[dict[str, Any]] = []
    for item, variant_dir, bench_data in raw_variants:
        outputs_npz = variant_dir / "outputs.npz"
        per_output = evaluate_npz_outputs(ref_npz, outputs_npz)
        agg_tensor = _aggregate_output_metrics(per_output)

        warnings: list[str] = []
        for out_name, metrics in per_output.items():
            if metrics.sqnr_mean_db < min_sqnr_db:
                warnings.append(
                    f"Output '{out_name}' SQNR mean ({metrics.sqnr_mean_db:.2f} dB) "
                    f"is below threshold ({min_sqnr_db:.2f} dB)."
                )
            if metrics.cosine_sim_mean < min_cosine_sim:
                warnings.append(
                    f"Output '{out_name}' CosineSim mean ({metrics.cosine_sim_mean:.5f}) "
                    f"is below threshold ({min_cosine_sim:.5f})."
                )

        variant_task: dict[str, float] | None = None
        variant_deltas: dict[str, float] | None = None
        if task_plugin:
            variant_task = run_task_plugin_on_npz(task_plugin, outputs_npz, labels_path)
            if ref_task_metrics is not None:
                variant_deltas = {
                    k: round(variant_task[k] - ref_task_metrics[k], 6)
                    for k in variant_task
                    if k in ref_task_metrics
                }

        backend_name = item["backend"]
        p50 = float(bench_data["latency_ms"]["p50"])
        speedup = (
            round(fp32_baseline_p50[backend_name] / p50, 4)
            if (backend_name in fp32_baseline_p50 and p50 > 0)
            else None
        )

        variants_summary.append(
            {
                "backend": backend_name,
                "backend_version": bench_data.get("backend_version", "unknown"),
                "device": bench_data.get("device", "unknown"),
                "precision": item["precision"],
                "batch_size": bench_data.get("batch_size", 1),
                "status": "WARN" if warnings else "OK",
                "warnings": warnings,
                "speedup_vs_fp32": speedup,
                "benchmark": {
                    "latency_ms": bench_data["latency_ms"],
                    "throughput_fps": bench_data["throughput_fps"],
                    "artifact_size_mb": bench_data["artifact_size_mb"],
                },
                "tensor_summary": agg_tensor,
                "tensor_metrics": {
                    name: m.model_dump(mode="json") for name, m in per_output.items()
                },
                "task_metrics": variant_task,
                "task_metrics_delta": variant_deltas,
                "task_metrics_display": _format_task_metrics_cell(variant_task, variant_deltas),
            }
        )

    summary: dict[str, Any] = {
        "run_id": context["run_id"],
        "run_name": context["run_name"],
        "created_at": context["created_at"],
        "environment": context["environment"],
        "model": context["model"],
        "thresholds": {
            "min_sqnr_db": min_sqnr_db,
            "min_cosine_sim": min_cosine_sim,
        },
        "reference_fp32": {
            "provider": "onnxruntime_cpu",
            "task_metrics": ref_task_metrics,
        },
        "variants": variants_summary,
    }

    summary_path = resolved_run / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    jinja_env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=False,
        keep_trailing_newline=True,
    )
    template = jinja_env.get_template("report.md.j2")
    rendered_md = template.render(summary=summary)

    report_path = resolved_run / "report.md"
    report_path.write_text(rendered_md, encoding="utf-8")

    return summary_path, report_path
