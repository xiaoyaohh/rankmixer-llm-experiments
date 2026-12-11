"""Run reproducible random search over RankMixer's two learning rates."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter, time_ns

from run_trial import run_trial


DENSE_RATES = (0.00025, 0.0005, 0.001, 0.002)
EMBED_RATES = (0.0025, 0.005, 0.01, 0.02)
BASELINE_RATES = (0.001, 0.01)
CANDIDATES = tuple(pair for pair in product(DENSE_RATES, EMBED_RATES)
                   if pair != BASELINE_RATES)


def run_search(choose_next, *, trials, mode, seed, output_dir, search_seed=None):
    """Execute and record trials, asking the strategy to choose each new pair."""
    if not 1 <= trials <= len(CANDIDATES):
        raise ValueError(f"trials must be between 1 and {len(CANDIDATES)}")

    project_dir = Path(__file__).resolve().parent
    run_dir = (project_dir / output_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    summary_file = run_dir / "summary.json"
    pending_file = run_dir / "summary.json.tmp"
    remaining = list(CANDIDATES)
    history = []
    best_trial = None
    started = perf_counter()

    for index in range(1, trials + 1):
        choice = choose_next(tuple(remaining), tuple(history))
        if choice not in remaining:
            raise ValueError(f"Strategy chose an unavailable configuration: {choice}")
        remaining.remove(choice)
        lr_dense, lr_embed = choice
        trial_dir = run_dir / f"trial_{index:03d}"
        record = {"trial": index, "lr_dense": lr_dense, "lr_embed": lr_embed}
        trial_started = perf_counter()
        print(f"Trial {index}/{trials}: dense={lr_dense}, embed={lr_embed}", flush=True)

        try:
            result = run_trial(lr_dense, lr_embed, trial_dir, seed=seed, mode=mode)
            auc = float(result["best_val_auc"])
            if not 0 <= auc <= 1:
                raise ValueError(f"Invalid validation AUC: {auc}")
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError) as error:
            record.update(status="failed", error=str(error))
            print(f"Trial {index} failed: {error}", flush=True)
        else:
            record.update(
                status="completed",
                best_val_auc=auc,
                result_file=f"{trial_dir.name}/result.json",
            )
            if best_trial is None or auc > best_trial["best_val_auc"]:
                best_trial = record
            print(f"Trial {index} best validation AUC: {auc:.6f}", flush=True)
        record["wall_seconds"] = perf_counter() - trial_started
        history.append(record)

        summary = {
            "mode": mode,
            "seed": seed,
            "search_seed": search_seed,
            "trial_limit": trials,
            "baseline_config": {"lr_dense": BASELINE_RATES[0], "lr_embed": BASELINE_RATES[1]},
            "search_space": {"lr_dense": DENSE_RATES, "lr_embed": EMBED_RATES},
            "trials": history,
            "best_trial": best_trial,
            "wall_seconds": perf_counter() - started,
        }
        pending_file.write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        pending_file.replace(summary_file)

    print(f"Search summary: {summary_file}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "baseline"], default="smoke")
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2024, help="RankMixer training seed")
    parser.add_argument("--search-seed", type=int, default=2024, help="Random-search seed")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.trials <= len(CANDIDATES):
        parser.error(f"--trials must be between 1 and {len(CANDIDATES)}")

    rng = random.Random(args.search_seed)

    def choose_random(remaining, _history):
        return rng.choice(remaining)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = Path("runs") / f"random_{args.mode}_{args.search_seed}_{time_ns()}"
    summary = run_search(
        choose_random,
        trials=args.trials,
        mode=args.mode,
        seed=args.seed,
        output_dir=output_dir,
        search_seed=args.search_seed,
    )
    return 0 if summary["best_trial"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())