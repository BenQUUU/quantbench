"""QuantBench command-line interface."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from quantbench.config import load_config
from quantbench.graph_prep import prepare_onnx_graph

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
) -> None:
    """Execute the full quantization, benchmarking, and evaluation pipeline."""
    typer.secho(
        f"Pipeline execution for '{config_path}' will be wired in Phase 4.",
        fg=typer.colors.YELLOW,
        err=True,
    )
    raise typer.Exit(code=2)


@app.command("report")
def report_cmd(
    run_dir: Annotated[
        Path,
        typer.Argument(help="Path to an existing run directory under runs/."),
    ],
) -> None:
    """Regenerate summary.json and report.md for an existing run directory."""
    typer.secho(
        f"Report generation for '{run_dir}' will be wired in Phase 4.",
        fg=typer.colors.YELLOW,
        err=True,
    )
    raise typer.Exit(code=2)
