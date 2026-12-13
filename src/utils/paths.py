"""Folders shared by the whole project, defined once so no module repeats them."""
from pathlib import Path

# Folder that holds config/, data/, src/ (two levels above this file).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Where trained models are saved and loaded (one .joblib file per model).
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
# Run logs, config snapshots and evaluation reports are written under here.
LOGS_DIR = PROJECT_ROOT / "logs"
