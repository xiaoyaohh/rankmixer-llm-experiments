"""Use DeepSeek to choose RankMixer experiments within a fixed learning-rate grid."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, time_ns
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from random_search import BASELINE_RATES, CANDIDATES, run_search


API_URL = "https://api.deepseek.com/chat/completions"
SYSTEM_PROMPT = (
    "You select learning rates for RankMixer click prediction on Criteo-5M. "
    "Maximize the best validation AUC within the trial limit. "
    "Choose one ID from the supplied candidates. Describe the actual change from reference "
    "and frame its expected effect as a hypothesis. Use only the supplied AUC observations. "
    "One measured configuration cannot establish a trend. To test the effect of one rate, "
    "hold the other fixed and name the rate that changes. Durations are wall-clock seconds. "
    "Return only a JSON object with exactly candidate_id and reason. "
    'Example JSON: {"candidate_id": 1, "reason": "固定一组学习率，观察另一组的影响"}. '
    "Use a short reason in Chinese about the next experiment."
)
HISTORY_FIELDS = (
    "trial", "lr_dense", "lr_embed", "status", "best_val_auc", "wall_seconds"
)


def request_choice(api_key, model, context):
    """Return a parsed decision and usage data from one DeepSeek request."""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "max_tokens": 256,
        "stream": False,
    }
    request = Request(
        API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=45) as response:
            data = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"DeepSeek returned HTTP {error.code}: {error.reason}") from error

    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("DeepSeek returned an empty decision")
    return json.loads(content), data.get("usage")


RATE_FIELDS = ("lr_dense", "lr_embed")


def changed_fields(pair, reference):
    return tuple(field for field, value in zip(RATE_FIELDS, pair) if value != reference[field])


def coordinate_options(remaining, observations, baseline):
    """Probe each rate against baseline, then search around the strongest measured pair."""
    completed = [trial for trial in observations if trial["status"] == "completed"]
    probed_fields = set()
    for trial in completed:
        differences = changed_fields((trial["lr_dense"], trial["lr_embed"]), baseline)
        if len(differences) == 1:
            probed_fields.add(differences[0])

    probes = []
    for pair in remaining:
        differences = changed_fields(pair, baseline)
        if len(differences) == 1 and differences[0] not in probed_fields:
            probes.append(pair)
    if probes:
        return baseline, probes, "baseline_probe"

    references = sorted(
        [baseline, *completed], key=lambda trial: trial.get("best_val_auc", float("-inf")),
        reverse=True,
    )
    for reference in references:
        neighbors = [pair for pair in remaining if len(changed_fields(pair, reference)) == 1]
        if neighbors:
            return reference, neighbors, "one_rate_followup"
    return references[0], remaining, "grid_exploration"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "baseline"], default="smoke")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2024, help="RankMixer training seed")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--policy", choices=["free", "coordinate"], default="free")
    parser.add_argument("--baseline-auc", type=float, help="Shared full-validation baseline AUC")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.trials <= len(CANDIDATES):
        parser.error(f"--trials must be between 1 and {len(CANDIDATES)}")
    if args.baseline_auc is not None and (
        args.mode != "baseline" or not 0 <= args.baseline_auc <= 1
    ):
        parser.error("--baseline-auc must be between 0 and 1 and is only for baseline mode")

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        parser.error("Set DEEPSEEK_API_KEY in this terminal before starting the Agent")

    project_dir = Path(__file__).resolve().parent
    run_name = f"agent_{args.mode}_{args.policy}_{time_ns()}"
    output_dir = args.output_dir or Path("runs") / run_name
    run_dir = (project_dir / output_dir).resolve()
    baseline = {"trial": "baseline", "lr_dense": BASELINE_RATES[0], "lr_embed": BASELINE_RATES[1]}
    if args.baseline_auc is not None:
        baseline["best_val_auc"] = args.baseline_auc

    def choose_next(remaining, history):
        observations = [
            {key: record[key] for key in HISTORY_FIELDS if key in record}
            for record in history
        ]
        if args.policy == "coordinate":
            reference, eligible, phase = coordinate_options(remaining, observations, baseline)
        else:
            reference = next(
                (record for record in reversed(observations) if record["status"] == "completed"),
                baseline,
            )
            eligible, phase = remaining, "free"

        candidates = [
            {"id": index, "lr_dense": lr_dense, "lr_embed": lr_embed}
            for index, (lr_dense, lr_embed) in enumerate(eligible, start=1)
        ]
        context = {
            "mode": args.mode,
            "trials_left": args.trials - len(history),
            "baseline": {key: value for key, value in baseline.items() if key != "trial"},
            "reference": reference,
            "history": observations,
            "candidates": candidates,
        }

        if args.policy == "coordinate":
            context["search_phase"] = phase
            for candidate, pair in zip(candidates, eligible):
                candidate["changes"] = changed_fields(pair, reference)

        started = perf_counter()
        choice, usage = request_choice(api_key, args.model, context)
        if not isinstance(choice, dict) or set(choice) != {"candidate_id", "reason"}:
            raise ValueError("Expected a JSON object with candidate_id and reason")
        candidate_id = choice["candidate_id"]
        if type(candidate_id) is not int or not 1 <= candidate_id <= len(candidates):
            raise ValueError("DeepSeek chose an ID outside the offered candidates")
        reason = choice["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("DeepSeek did not provide a selection reason")

        selected = candidates[candidate_id - 1]
        changes = {
            field: {"from": reference[field], "to": selected[field]}
            for field in RATE_FIELDS
            if selected[field] != reference[field]
        }
        decision = {
            "trial": len(history) + 1,
            "model": args.model,
            "policy": args.policy,
            "phase": phase,
            "selected": selected,
            "reference": reference,
            "changed_from_reference": changes,
            "reason": reason.strip(),
            "api_seconds": perf_counter() - started,
            "usage": usage,
        }
        with (run_dir / "decisions.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(decision, ensure_ascii=False) + "\n")
        change_label = ", ".join(changes)
        print(f"Agent trial {decision['trial']} vs {reference['trial']} ({change_label}): "
              f"{decision['reason']}", flush=True)
        return eligible[candidate_id - 1]

    try:
        summary = run_search(
            choose_next, trials=args.trials, mode=args.mode, seed=args.seed, output_dir=run_dir
        )
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"Agent search stopped: {error}\n")
    return 0 if summary["best_trial"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())