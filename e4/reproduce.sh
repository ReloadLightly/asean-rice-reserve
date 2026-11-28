#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-artifacts/e4-reproduction}
figures=${2:-$out/figures}
python=.venv310/bin/python
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/asean-rice-matplotlib}
"$python" -m e4.release --archives-only
"$python" -u -m e4.train --output "$out" --regime all --seeds 0 1 2 3 4 --workers 3 --resume
"$python" -m e4.evaluate --output "$out"
"$python" -m e4.subgroups --output "$out"
"$python" -m e4.report --output "$out" --figures "$figures"
"$python" -m e4.episode --output "$out"
"$python" -m e4.verify --output "$out"
"$python" -m e4.release --output "$out" --figures "$figures"
