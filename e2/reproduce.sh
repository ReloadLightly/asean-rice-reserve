#!/usr/bin/env bash
# Run from the checkout with the E1 Python environment installed.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-artifacts/e2-reproduction}
figure_dir=${2:-$output/figures}
python=.venv310/bin/python
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/asean-rice-matplotlib}
"$python" -m e2.replicate --output "$output"
"$python" -m e2.modal --output "$output"
resume=()
if [[ -f "$output/run_manifest.json" ]]; then
    resume=(--resume)
fi
"$python" -u -m e2.compare --output "$output" "${resume[@]}"
"$python" -m e2.exact_spot --output "$output/exact_spot.csv"
"$python" -m e2.decision --output "$output" --figure-output "$figure_dir"
"$python" -m e2.audit --output "$output" --figure-output "$figure_dir"
