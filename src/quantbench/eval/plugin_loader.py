"""Dynamic loader for user-provided task evaluation plugins."""

from __future__ import annotations

from collections.abc import Callable
import importlib.util
from pathlib import Path

import numpy as np

TaskEvalFn = Callable[[dict[str, np.ndarray], str | None], dict[str, float]]


def load_task_plugin(plugin_spec: str) -> TaskEvalFn:
    """Load an evaluation callable from '<path_to_py>:<function_name>'."""
    module_path_str, sep, func_name = plugin_spec.rpartition(":")
    if not sep or not module_path_str.strip() or not func_name.strip():
        raise ValueError(
            f"Invalid task_plugin '{plugin_spec}'. Expected '<path_to_py>:<function_name>'."
        )

    script_path = Path(module_path_str).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Task plugin file not found: {script_path}")

    module_name = f"_quantbench_plugin_{script_path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for plugin: {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    fn = getattr(module, func_name, None)
    if not callable(fn):
        raise AttributeError(
            f"Plugin '{script_path}' does not define a callable '{func_name}'"
        )
    return fn


def run_task_plugin_on_npz(
    plugin_spec: str,
    outputs_npz: Path,
    labels_path: Path | None = None,
) -> dict[str, float]:
    """Load a single outputs.npz bundle, execute the task plugin, and return float metrics."""
    if not outputs_npz.is_file():
        raise FileNotFoundError(f"Outputs .npz not found for task evaluation: {outputs_npz}")

    evaluate_fn = load_task_plugin(plugin_spec)
    labels_arg = str(labels_path) if labels_path is not None else None

    with np.load(outputs_npz) as data:
        outputs = {key: data[key] for key in data.files}

    raw_metrics = evaluate_fn(outputs, labels_arg)
    if not isinstance(raw_metrics, dict):
        raise TypeError(
            f"Task plugin '{plugin_spec}' must return dict[str, float], "
            f"got {type(raw_metrics).__name__}"
        )

    return {str(name): float(value) for name, value in raw_metrics.items()}
