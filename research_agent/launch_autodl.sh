#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "${RANKMIXER_PROJECT:-$here/..}" && pwd)
python=$(command -v "${RANKMIXER_PYTHON:-python3}")
data="$project/benchmark/tasks/rankmixer_task/environment/datasets/criteo5m/input"
baseline="$project/experiments/codex_formal_seed2024/baseline"
budget=${1:-21600}
if [[ $# -gt 1 || ! "$budget" =~ ^[1-9][0-9]*$ ]]; then
  echo 'Usage: bash research_agent/launch_autodl.sh [budget_seconds]' >&2
  exit 2
fi

old="$project/experiments/final_config_seed2025"
if [[ -s "$old/pid" ]]; then
  read -r pid < "$old/pid"
  if [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/cmdline" ]] &&
     tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fx "$old/run_pair.sh" >/dev/null; then
    echo 'The previous seed-2025 experiment still has a live process. Free that GPU before starting this run.' >&2
    exit 3
  fi
fi

reference_auc=$(bash "$here/preflight_autodl.sh" --reference-auc)
test -s "$data/meta.json"
test -x "$here/sandbox_exec.py"
test -s /var/lib/rankmixer-research-runtime/manifest.json
if [[ -z "${DEEPSEEK_API_KEY:-}" ]]; then
  read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
  printf '\n'
  test -n "$DEEPSEEK_API_KEY"
fi
export DEEPSEEK_API_KEY

parent=$(mktemp -d "$project/experiments/autonomous_$(date +%Y%m%d_%H%M%S)_XXXXXX")
output="$parent/run"
log="$parent/controller.log"
nohup "$python" -u "$here/runner.py" \
  --baseline-project "$baseline" \
  --baseline-checkpoint "$baseline/run/baseline_best.pt" \
  --baseline-auc "$reference_auc" \
  --baseline-evidence "$here/baseline_evidence.txt" \
  --data-root "$data" \
  --sandbox-wrapper "$here/sandbox_exec.py" \
  --budget-seconds "$budget" \
  --output-dir "$output" > "$log" 2>&1 < /dev/null &
pid=$!
unset DEEPSEEK_API_KEY
printf '%s\n' "$pid" > "$parent/pid"
printf 'PID: %s\nLog: %s\nResults: %s\n' "$pid" "$log" "$output"
printf 'Follow: tail -n 20 -F %q\nStop: touch %q\n' "$log" "$output/STOP"
