"""Verify published metrics and frozen sources against the four local evidence archives.

Original archives are intentionally excluded from Git. This check needs the
local_only/archives copies and reads only specified source/metric members.
"""
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    provenance = json.loads((ROOT / "results/provenance.json").read_text(encoding="utf-8"))
    metrics = json.loads((ROOT / "results/metrics.json").read_text(encoding="utf-8"))
    archives = {}
    try:
        for name, entry in provenance["archives"].items():
            path = ROOT / entry["local_location"]
            if not path.is_file():
                raise SystemExit(f"Missing local archive: {entry['local_location']}")
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"], name
            archives[name] = tarfile.open(path)

        def read(name, member):
            return archives[name].extractfile(member).read()

        def load(name, member):
            return json.loads(read(name, member))

        for name, row in metrics["seed2024_search"].items():
            summary = load(name, row["summary_member"])
            assert summary["baseline_auc"] == row["baseline_auc"]
            assert summary["best"]["id"] == row["best_id"]
            assert summary["best"]["auc"] == row["best_auc"]
            assert len(summary["trials"]) == row["recorded_trials_including_smoke_and_failures"]
            assert sum(t.get("status") == "evaluated" for t in summary["trials"]) == row["independently_evaluated_candidates"]
            evaluation = load(name, row["best_evaluation_member"])
            assert evaluation["best_val_auc"] == row["best_auc"] and evaluation["val_rows"] == 500000

        for name, entry in provenance["sources"].items():
            for filename, file in entry["files"].items():
                frozen = read("seed2025_protocol", file["protocol_member"])
                assert frozen == read("seed2025_results", file["executed_result_member"])
                assert frozen == (ROOT / "research_agent/sources" / name / filename).read_bytes()
                assert hashlib.sha256(frozen).hexdigest() == file["sha256"]
                if "search_archive" in file:
                    search = next(k for k, v in provenance["archives"].items() if v["archive"] == file["search_archive"])
                    assert frozen == read(search, file["search_member"])
            row = metrics["seed2025_frozen_replication_and_ablation"][name]
            final = load("seed2025_results", f"{name}/final.json")
            evaluation = load("seed2025_results", row["evaluation_member"])
            train = load("seed2025_results", f"{name}/train/output/result.json")
            assert final["auc"] == evaluation["best_val_auc"] == row["auc"]
            assert train["steps"] == row["training_steps"] == 5862
            assert train["seed"] == 2025 and train["train_batch_size"] == 2048
            assert len(train["epoch_val_auc"]) == 3 and evaluation["val_rows"] == 500000

        for filename in ("runner.py", "worker.py", "candidate_policy.py", "frozen_config.json"):
            assert read("seed2025_protocol", filename) == (ROOT / "research_agent" / filename).read_bytes(), filename
        early = json.loads((ROOT / "results/early_direct_experiment.json").read_text(encoding="utf-8"))
        early_path = ROOT / early["evidence"]["archive"]
        with early_path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == early["evidence"]["sha256"]
        with tarfile.open(early_path) as archive:
            comparison = json.load(archive.extractfile("comparison.json"))
            assert comparison["baseline"]["best_val_auc"] == early["baseline_auc"]
            assert comparison["dense_warmup"]["best_val_auc"] == early["candidate_auc"]
            assert comparison["candidate_minus_baseline_auc"] == early["delta_auc"]
            assert comparison["best_score_in_this_run"] == "baseline"
        report = {"status": "passed", "early_direct_control": "passed", "archives_verified": len(archives) + 1, "frozen_source_files_verified": 10,
                  "seed2024_evaluated_candidates": [32, 26], "seed2025_independent_evaluations": 5,
                  "scope": "archived evidence verification; no checkpoint or GPU recomputation"}
        (ROOT / "results/evidence_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("Evidence verification passed: 5 archives, 10 frozen files, 2 searches and 5 replications.")
    finally:
        for archive in archives.values():
            archive.close()


if __name__ == "__main__":
    main()
