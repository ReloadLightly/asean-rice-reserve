#!/usr/bin/env bash
# Run against E2's archived checkpoints in this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-artifacts/e3-reproduction}
figures=${2:-$output/figures}
python=.venv310/bin/python
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/asean-rice-matplotlib}
"$python" -m e3.archive --output "$output"
"$python" -u -m e3.train --output "$output/training" --resume
"$python" -u -m e3.evaluate --output "$output"
"$python" -m e3.episode --output "$output"
"$python" -m e3.report --output "$output" --figures "$figures"
"$python" -m e3.spillovers --output "$output"
"$python" -m e3.audit --output "$output" --figures "$figures"
