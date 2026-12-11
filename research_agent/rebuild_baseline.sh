#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "${RANKMIXER_PROJECT:-$here/..}" && pwd)
python=$(command -v "${RANKMIXER_PYTHON:-python3}")
target="$project/experiments/codex_formal_seed2024/baseline"
data="$project/benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input"

test -s "$data/train/numericals.npy"
test -s "$data/val/labels.npy"
mkdir -p "$target"
exec 9>"$target/rebuild.lock"
flock -n 9 || { echo 'A baseline rebuild is already running.' >&2; exit 3; }

if [[ -s "$target/run/result.json" && -s "$target/run/baseline_best.pt" ]]; then
  bash "$here/preflight_autodl.sh" --reference-auc
  exit 0
fi

if [[ -e "$target/run" ]]; then
  previous="$target/incomplete_run_$(date +%Y%m%d_%H%M%S)_$$"
  mv -T -n "$target/run" "$previous"
  echo "Saved previous partial results in $previous"
fi

for source in train.py numeric_projection.py; do
  if [[ -e "$target/$source" ]]; then
    cmp "$project/$source" "$target/$source"
  else
    cp "$project/$source" "$target/"
  fi
done
if [[ ! -e "$target/benchmark" ]]; then
  ln -s "$project/benchmark" "$target/benchmark"
fi

"$python" -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.__version__, torch.cuda.get_device_name())'
if ! "$python" -c 'import sklearn; assert sklearn.__version__ == "1.9.1"' >/dev/null 2>&1; then
  timeout 900 "$python" -m pip install --no-input --disable-pip-version-check \
    --timeout 30 --retries 2 --index-url https://mirrors.aliyun.com/pypi/simple/ scikit-learn==1.9.1
fi

date -Is
"$python" -u "$target/train.py" --mode baseline --seed 2024 \
  --lr-dense 0.001 --lr-embed 0.01 --output-dir "$target/run"
cat "$target/run/result.json"
printf '\n'
bash "$here/preflight_autodl.sh" --reference-auc
