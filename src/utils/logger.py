"""One-line logging setup so every module logs in the same format."""
from datetime import datetime
import logging
from pathlib import Path
from typing import Optional, Union

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_LOG_DIR = PROJECT_ROOT / "logs" / "runs"


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[Union[str, Path]] = None,
    run_id: Optional[str] = None,
    log_to_file: bool = True,
) -> Optional[Path]:
    """Configure the root logger for console and optional file output.

    Args:
        level: Logging level name (e.g., ``"INFO"``, ``"DEBUG"``).
        log_dir: Directory where run log files are saved. Defaults to ``logs/runs/``.
        run_id: Timestamp or identifier for the log filename. Generated if omitted.
        log_to_file: Whether to also write logs to a file in ``log_dir``.

    Returns:
        Path to the created log file if ``log_to_file`` is True, else ``None``.
    """
    log_level = getattr(logging, str(level).upper(), logging.INFO)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    log_file: Optional[Path] = None

    if log_to_file:
        target_dir = Path(log_dir) if log_dir else DEFAULT_RUN_LOG_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = run_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        log_file = target_dir / f"run_{stamp}.log"
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=log_level,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
        handlers=handlers,
        force=True,  # replace any handlers set earlier (e.g. by a notebook)
    )
    return log_file
