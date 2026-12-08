#!/usr/bin/env bash
# Reproduce the whole project: data -> notebook -> tests
set -euo pipefail
cd "$(dirname "$0")"
python src/generate_data.py
python notebooks/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb --ExecutePreprocessor.timeout=1800
python -m pytest -q tests
echo "Done. See notebooks/analysis.ipynb, reports/results.json and reports/figures/"
