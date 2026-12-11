#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "${RANKMIXER_PROJECT:-$here/..}" && pwd)
python=$(command -v "${RANKMIXER_PYTHON:-python3}")
data="$project/benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input"
baseline="$project/experiments/codex_formal_seed2024/baseline"

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --reference-auc ) ]]; then
  echo 'Usage: bash research_agent/preflight_autodl.sh [--reference-auc]' >&2
  exit 2
fi
if [[ ! -s "$baseline/run/baseline_best.pt" || ! -s "$baseline/run/result.json" ]]; then
  printf 'Original baseline checkpoint or result.json is missing in %s/run\n' "$baseline" >&2
  exit 2
fi
reference_auc=$("$python" - "$baseline/run/result.json" <<'PY'
import json
import math
import sys
from pathlib import Path

try:
    result = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    if not isinstance(result, dict) or result.get('mode') != 'baseline':
        raise ValueError('expected mode=baseline')
    seed, epoch = result.get('seed'), result.get('best_epoch')
    if type(seed) is not int or seed != 2024:
        raise ValueError('expected seed=2024')
    if type(epoch) is not int or epoch not in (1, 2, 3):
        raise ValueError('expected best_epoch from 1 through 3')
    for name, expected in (('lr_dense', 0.001), ('lr_embed', 0.01)):
        value = result.get(name)
        if type(value) not in (int, float) or value != expected:
            raise ValueError(f'expected {name}={expected}')
    auc = result.get('best_val_auc')
    if type(auc) not in (int, float) or not 0 <= auc <= 1 or not math.isfinite(auc):
        raise ValueError('expected a finite best_val_auc in [0, 1]')
except (OSError, ValueError) as error:
    raise SystemExit(f'Invalid baseline result: {error}')
print(auc)
PY
)
if [[ $# -eq 1 ]]; then
  printf '%s\n' "$reference_auc"
  exit 0
fi

test -s "$data/meta.json"
test -x "$here/sandbox_exec.py"
"$python" "$here/sandbox_exec.py" --prepare --source-python "$python" --data-root "$data"

probe=$(mktemp -d "$project/experiments/autonomous_preflight_XXXXXX")
mkdir "$probe/source"
cp "$baseline/numeric_projection.py" "$probe/source/"
cp "$here/default_recipe.py" "$probe/source/recipe.py"
"$here/sandbox_exec.py" "$python" -u "$here/worker.py" --candidate "$probe/source" \
  --data-root "$data" --output "$probe/smoke" --mode smoke
"$here/sandbox_exec.py" "$python" -u "$here/worker.py" --candidate "$probe/source" \
  --data-root "$data" --output "$probe/score" --mode evaluate \
  --checkpoint "$baseline/run/baseline_best.pt"

"$python" - "$probe" "$data" "$reference_auc" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

probe, data = map(Path, sys.argv[1:3])
expected_auc = float(sys.argv[3])
smoke = json.loads((probe / 'smoke/result.json').read_text())
scoring = json.loads((probe / 'score/result.json').read_text())
assert smoke['device'] == scoring['device'] == 'cuda'
assert smoke['steps'] == 4
labels = np.load(data / 'val/labels.npy', mmap_mode='r', allow_pickle=False).reshape(-1)
scores = np.load(probe / 'score/predictions.npy', allow_pickle=False)
assert scores.shape == labels.shape and len(labels) == scoring['val_rows'] == 500000
assert np.isfinite(scores).all()
auc = float(roc_auc_score(labels, scores))
assert abs(auc - scoring['best_val_auc']) <= 1e-8
if abs(auc - expected_auc) > 1e-8:
    raise SystemExit(f'Reference AUC mismatch: expected {expected_auc:.12f}, independently scored {auc:.12f}')
print(f'CUDA smoke and reference scoring passed: {auc:.12f}')
PY
printf 'Preflight files: %s\n' "$probe"
