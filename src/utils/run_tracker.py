"""Utilities for function call tracking, config snapshots, and evaluation reports."""
from datetime import datetime
from functools import wraps
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, TypeVar, Union

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_LOG_DIR = PROJECT_ROOT / "logs" / "configs"
DEFAULT_EVAL_LOG_DIR = PROJECT_ROOT / "logs" / "evaluations"

F = TypeVar("F", bound=Callable[..., Any])


def log_function(func: F) -> F:
    """Decorator that logs function start, completion time, and any raised error.

    Args:
        func: The function to wrap.

    Returns:
        Wrapped function with automatic execution logging.
    """
    logger = logging.getLogger(func.__module__)

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        logger.info("START %s", func.__qualname__)
        start_time = time.perf_counter()
        try:
            result = func(*args, **kwargs)
        except Exception:
            elapsed = time.perf_counter() - start_time
            logger.exception("ERROR %s failed after %.3fs", func.__qualname__, elapsed)
            raise
        elapsed = time.perf_counter() - start_time
        logger.info("END   %s (%.3fs)", func.__qualname__, elapsed)
        return result

    return wrapper  # type: ignore[return-value]


def snapshot_config(
    config: Dict[str, Any],
    output_dir: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
) -> Path:
    """Save a timestamped copy of ``config.yaml`` for reproducibility.

    Args:
        config: Parsed configuration dictionary.
        output_dir: Directory to save snapshots. Defaults to ``logs/configs/``.
        run_id: Optional run identifier/timestamp for the filename.

    Returns:
        Path to the saved config snapshot file.
    """
    target_dir = Path(output_dir) if output_dir else DEFAULT_CONFIG_LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = run_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    snapshot_path = target_dir / f"config_{stamp}.yaml"
    with open(snapshot_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return snapshot_path


def save_evaluation_report(
    report: Dict[str, Any],
    output_dir: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
) -> Path:
    """Save an evaluation report as JSON under ``logs/evaluations/``.

    Args:
        report: Evaluation metrics/results dictionary.
        output_dir: Directory to save reports. Defaults to ``logs/evaluations/``.
        run_id: Optional run identifier/timestamp for the filename.

    Returns:
        Path to the saved evaluation report file.
    """
    target_dir = Path(output_dir) if output_dir else DEFAULT_EVAL_LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = run_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    report_path = target_dir / f"eval_{stamp}.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, default=str)
    return report_path
