"""QuantBench command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import ValidationError
import typer

from quantbench.config import load_config
from quantbench.graph_prep import prepare_onnx_graph
from quantbench.pipeline import run_pipeline
from quantbench.reporting import generate_report
from quantbench.runners import WorkerExecutionError

app = typer.Typer(
    name="quantbench",
    help="Post-Training Quantization (PTQ) and benchmarking orchestrator for ONNX CV models.",
    no_args_is_help=True,
    add_completion=False,
)


@app.command("validate-config")
def validate_config_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to the experiment YAML configuration file."),
    ],
    check_files: Annotated[
        bool,
        typer.Option(
            "--check-files",
            help="Verify that referenced ONNX model and .npz files exist and pass ONNX checks.",
        ),
    ] = False,
) -> None:
    """Validate an experiment YAML configuration file."""
    try:
        cfg = load_config(config_path, check_files=check_files)
        if check_files:
            graph_info = prepare_onnx_graph(
                cfg.model.onnx_path,
                opset_min=cfg.model.opset_min,
                simplify=False,
            )
            unknown_inputs = set(cfg.model.input_shapes) - set(graph_info.inputs)
            if unknown_inputs:
                raise ValueError(
                    f"model.input_shapes defines unknown ONNX inputs {sorted(unknown_inputs)}. "
                    f"Graph inputs: {sorted(graph_info.inputs)}"
                )
    except (FileNotFoundError, ValidationError, ValueError, RuntimeError) as exc:
        typer.secho(f"Configuration invalid: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    enabled_backends = [b.name for b in cfg.backends if b.enabled]
    typer.secho(
        f"Config '{cfg.run_name}' is valid "
        f"(precisions={cfg.quantization.precisions}, backends={enabled_backends}).",
        fg=typer.colors.GREEN,
    )


@app.command("run")
def run_cmd(
    config_path: Annotated[
        Path,
        typer.Argument(help="Path to the experiment YAML configuration file."),
    ],
    runs_dir: Annotated[
        Path,
        typer.Option("--runs-dir", help="Root directory where run folders are created."),
    ] = Path("runs"),
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Optional custom run identifier."),
    ] = None,
) -> None:
    """Execute the full quantization, benchmarking, and evaluation pipeline."""
    try:
        created_dir = run_pipeline(
            config_path,
            runs_root=runs_dir,
            run_id=run_id,
            progress_callback=lambda msg: typer.echo(f"[quantbench] {msg}"),
        )
    except (
        FileNotFoundError,
        ValidationError,
        ValueError,
        RuntimeError,
        WorkerExecutionError,
        KeyError,
        AttributeError,
        TypeError,
    ) as exc:
        typer.secho(f"Run failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho(f"Run completed: {created_dir}", fg=typer.colors.GREEN)
    typer.echo(f"  Summary JSON: {created_dir / 'summary.json'}")
    typer.echo(f"  Markdown report: {created_dir / 'report.md'}")


@app.command("report")
def report_cmd(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Path to an existing run directory under runs/."),
    ],
) -> None:
    """Regenerate summary.json and report.md for an existing run directory."""
    try:
        summary_path, report_path = generate_report(run_dir)
    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        KeyError,
        AttributeError,
        TypeError,
    ) as exc:
        typer.secho(f"Report generation failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho("Report generated successfully:", fg=typer.colors.GREEN)
    typer.echo(f"  Summary JSON: {summary_path}")
    typer.echo(f"  Markdown report: {report_path}")
