"""Saves a timestamped copy of the config used for each run, so a run can be traced back to its settings."""
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from src.utils.paths import LOGS_DIR

DEFAULT_CONFIG_LOG_DIR = LOGS_DIR / "configs"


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
