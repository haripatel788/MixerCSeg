#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo 'Usage: bash run_research.sh DATASET CHECKPOINT RESULTS [DEVICE] [MAX_SAMPLES]' >&2
  exit 2
fi
PYTHON=${PYTHON:-python}
args=(--dataset_path "$1" --checkpoint "$2" --results_dir "$3" --device "${4:-cuda:0}")
if [[ $# -eq 5 ]]; then args+=(--max_samples "$5"); fi
"$PYTHON" -m unittest discover -s tests -v
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.__version__, torch.version.cuda)'
"$PYTHON" test.py "${args[@]}"
