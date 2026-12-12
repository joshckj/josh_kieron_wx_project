"""Load ``config.yaml`` into a plain dictionary."""
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from src.utils.run_tracker import snapshot_config

# Folder that holds config/, data/, src/ (two levels above this file).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

# Sections every other module expects to find.
REQUIRED_SECTIONS = ("data", "features")


def load_config(
    path: Optional[Union[str, Path]] = None,
    snapshot: bool = True,
) -> Dict[str, Any]:
    """Read the YAML config file.

    Args:
        path: Config file to read. Defaults to ``config/config.yaml`` in the
            project root, wherever the script is run from.
        snapshot: Whether to save a timestamped copy under ``logs/configs/``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty or a required section is missing.
    """
    # Use the path given, otherwise the default one in the project root.
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    # Stop with a clear message instead of a confusing error from the YAML reader.
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # safe_load only builds plain Python types (dict, list, str...), so a config file cannot run code.
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    # An empty file gives None, and a list or text is not a set of sections.
    if not isinstance(config, dict):
        raise ValueError(f"Config file {config_path} is empty or not a mapping.")

    # Report every missing section at once, so they can all be fixed in one go.
    missing = [name for name in REQUIRED_SECTIONS if name not in config]
    if missing:
        raise ValueError(f"Config file {config_path} is missing section(s): {missing}")
    # Keep a timestamped copy of the settings, so each run can be traced back to its config.
    if snapshot:
        snapshot_config(config)
    return config
