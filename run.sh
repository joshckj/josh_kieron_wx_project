#!/usr/bin/env bash
# Runs the machine learning pipeline (src/main.py) from the project root.
#
# Usage:
#   ./run.sh                                           train, evaluate and save all three models
#   ./run.sh --models random_forest logistic_regression   train only the models listed
#   ./run.sh --mode evaluate                           evaluate the saved models, nothing is retrained
#   ./run.sh --mode evaluate --models random_forest    evaluate only some of the saved models
#
# Every argument is passed on to "python -m src.main", so the options are the
# same as in the README (section 3). All other settings are in config/config.yaml.
# Install the packages first with: pip install -r requirements.txt
# To run the pipeline in Docker instead, use "make deploy" (see the Makefile).

# Stop at the first error, on unset variables, and when a command in a pipe fails
set -euo pipefail

# Run from the folder this script is in (the project root), wherever it is called from,
# so the relative paths in config/config.yaml (data/, saved_models/) resolve correctly
cd "$(dirname "$0")"

# Use python3 if it exists (macOS and Linux), otherwise python (Windows Git Bash, conda)
if command -v python3 > /dev/null 2>&1; then
    PYTHON=python3
elif command -v python > /dev/null 2>&1; then
    PYTHON=python
else
    echo "Python was not found. Install Python 3.11 and run: pip install -r requirements.txt" >&2
    exit 1
fi

# Run the pipeline and pass on every argument given to this script
"$PYTHON" -m src.main "$@"
