"""Reproduce the report's validation-selected replay on days 12 to 14.

With the project's Python dependencies installed, run from repository root:
    python path/to/reproduce_later_replay.py --output later_replay_results.csv

Use --repo-root to point to a checkout elsewhere. The script uses the saved
five-model ablation bundle and seed-42 validation sweep from revision 49d3ac7.
It exports test forecasts to a temporary directory and writes one results CSV.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import pandas as pd

VALIDATION_CAPS = {
    "steady_01": 4317,
    "steady_02": 4317,
    "bursty_01": 5000,
    "bursty_02": 4550,
}


def select_headrooms(sweep, workloads, models):
    """Select this report's settings from validation results alone."""
    expected = pd.MultiIndex.from_product([workloads, models], names=["workload_id", "model"])
    candidate = sweep.loc[sweep["workload_id"].isin(workloads) & sweep["model"].isin(models)].copy()
    candidate["validation_cap"] = candidate["workload_id"].map(VALIDATION_CAPS)
    feasible = candidate.loc[candidate["server_minutes"].le(candidate["validation_cap"])]
    selected = (
        feasible.sort_values(["slo_violation_rate", "server_minutes", "headroom"])
        .drop_duplicates(["workload_id", "model"])
        .set_index(["workload_id", "model"])
    )
    if not expected.isin(selected.index).all():
        missing = expected.difference(selected.index).tolist()
        raise ValueError(f"No validation setting meets the cap for {missing}")
    return selected.loc[expected].reset_index()


def export_test_forecasts(repo_root, temporary_output):
    part1 = repo_root / "part1"
    bundle = part1 / "outputs" / "underprediction_ablation_v1"
    shutil.copytree(bundle / "models", temporary_output / "models")
    (temporary_output / "forecasts").mkdir()
    (temporary_output / "metrics").mkdir()
    subprocess.run(
        [sys.executable, "-B", "src/ablation.py", "--split", "test",
         "--output-root", str(temporary_output)],
        cwd=part1,
        check=True,
    )
    return temporary_output / "forecasts" / "test.csv"


def replay(repo_root):
    sys.path.insert(0, str(repo_root))
    from part2.simulator import load_replay_inputs, simulate_replay
    from part3.src.metrics import summarize_run

    sim_config = json.loads((repo_root / "part2/config.json").read_text())
    sim_config["random_seed"] = 42
    settings = json.loads((repo_root / "part3/configs/part3.json").read_text())
    sweep = pd.read_csv(repo_root / "part3/outputs/metrics/headroom_sweep.csv")
    selected = select_headrooms(sweep, settings["workloads"], settings["forecast_models"])
    start = settings["test_scoring_start_minute"]
    end = settings["test_scoring_end_minute"]

    with TemporaryDirectory(prefix="autoscaling-later-") as scratch:
        scratch = Path(scratch)
        test_forecasts = export_test_forecasts(repo_root, scratch)
        traffic, forecasts = load_replay_inputs(
            repo_root / "part1/data/processed/traffic.csv", test_forecasts
        )
        accuracy = pd.read_csv(scratch / "metrics/forecast_test.csv")

    test = traffic.loc[traffic["split"].eq("test")]
    target_counts = test.set_index(["workload_id", "minute"])["request_count"]
    rows = []
    for selection in selected.itertuples(index=False):
        workload, model = selection.workload_id, selection.model
        model_predictions = forecasts.loc[
            forecasts["workload_id"].eq(workload) & forecasts["model"].eq(model)
        ]
        targets = model_predictions["target_minute"].sort_values().tolist()
        if targets != list(range(start, end + 1)):
            raise ValueError(f"Expected one test forecast per scored minute for {workload}/{model}")
        actual = target_counts.loc[workload].reindex(model_predictions["target_minute"]).to_numpy()
        errors = model_predictions["predicted_count"].to_numpy() - actual
        scored = simulate_replay(
            test, forecasts, sim_config, policy="forecast_headroom",
            workload_id=workload, model=model, headroom_factor=selection.headroom,
        )
        service = summarize_run(
            scored["request_outcomes"], scored["minute_logs"], start, end, settings["slo_seconds"]
        )
        rows.append({
            "workload_id": workload,
            "model": model,
            "headroom": selection.headroom,
            "validation_cap": selection.validation_cap,
            "validation_server_minutes": selection.server_minutes,
            "validation_slo_violation_rate": selection.slo_violation_rate,
            "test_seed": sim_config["random_seed"],
            "test_samples": len(targets),
            "test_mae": abs(errors).mean(),
            "test_rmse": (errors ** 2).mean() ** 0.5,
            **{f"test_{key}": value for key, value in service.items()},
        })

    results = pd.DataFrame(rows)
    paired = results.merge(accuracy, on=["workload_id", "model"], validate="one_to_one")
    if len(paired) != len(results) or not (
        (paired["test_samples"] == paired["n_samples"]).all()
        and (paired["test_mae"] - paired["mae"]).abs().lt(1e-9).all()
        and (paired["test_rmse"] - paired["rmse"]).abs().lt(1e-9).all()
    ):
        raise ValueError("Recomputed test accuracy differs from the Part 1 test export")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("later_replay_results.csv"))
    args = parser.parse_args()
    results = replay(args.repo_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Saved {len(results)} replay results to {args.output}")


if __name__ == "__main__":
    main()
