#!/bin/bash
set -euo pipefail

repo_dir="${REPO_DIR:-/u/yplee/projects/hydrotestbed_delta}"
venv_path="${VENV_PATH:-${repo_dir}/venv}"

python -m venv "$venv_path"
source "$venv_path/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "$repo_dir/requirements.txt"

echo "Environment ready: $venv_path"
