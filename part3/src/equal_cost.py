"""Equal-cost comparison: read SLO off each model's cost curve at a shared budget.

Single headroom-pair comparisons put each method at a different server cost, so
their SLO rates are not directly comparable. The headroom sweep already traces SLO
violation rate vs server-minutes for every method; this module interpolates each
method's SLO onto a common server-minute grid (the overlap of all methods' cost
ranges, so no extrapolation) and ranks methods at equal cost. It is pure
post-processing of headroom_sweep.csv — no simulator calls.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from part3.src.headroom import COLORS, MARKERS, MODEL_ORDER, PATTERNS

REPO_ROOT = Path(__file__).parents[2]
PART3_CONFIG = REPO_ROOT / "part3" / "configs" / "part3.json"
SWEEP_CSV = REPO_ROOT / "part3" / "outputs" / "metrics" / "headroom_sweep.csv"
OUTPUT_CSV = REPO_ROOT / "part3" / "outputs" / "metrics" / "equal_cost_comparison.csv"
FIGURE_OUTPUT = REPO_ROOT / "part3" / "outputs" / "figures" / "equal_cost_comparison.png"

N_BUDGETS = 5
# Single cost point (reactive) or otherwise curve-less models cannot be interpolated.
EXCLUDE_MODELS = {"reactive", "seasonal_naive"}


def equal_cost_curves(sweep_df, workload_id, models, n_budgets=N_BUDGETS,
                      monotone_envelope=True):
    """Interpolate each model's SLO at shared server-minute budgets for one workload.

    Returns a long DataFrame with columns [workload_id, pattern, server_minute_budget,
    model, interpolated_slo_violation_rate, rank], or None when the models share no
    common cost range (e.g. flat/degenerate workloads collapsed to one cost point).
    """
    sub = sweep_df.loc[
        sweep_df["workload_id"].eq(workload_id)
        & ~sweep_df["model"].isin(EXCLUDE_MODELS)
    ].dropna(subset=["server_minutes", "slo_violation_rate"])

    curves = {}
    for model in models:
        m = sub.loc[sub["model"].eq(model)]
        if m.empty:
            continue
        # np.interp needs strictly increasing x; collapse duplicate costs by mean SLO.
        curve = (
            m.groupby("server_minutes", as_index=False)["slo_violation_rate"]
            .mean()
            .sort_values("server_minutes")
        )
        if len(curve) < 2:
            continue  # single cost point: no curve to read off.
        curves[model] = curve

    if len(curves) < 2:
        return None

    grid_lo = max(c["server_minutes"].iloc[0] for c in curves.values())
    grid_hi = min(c["server_minutes"].iloc[-1] for c in curves.values())
    if grid_lo >= grid_hi:
        return None  # no overlapping cost range across models.

    budgets = np.linspace(grid_lo, grid_hi, n_budgets)

    rows = []
    for model, curve in curves.items():
        x = curve["server_minutes"].to_numpy(dtype=float)
        y = curve["slo_violation_rate"].to_numpy(dtype=float)
        if monotone_envelope:
            # "Best SLO achievable at or below this cost" — removes upward noise.
            y = np.minimum.accumulate(y)
        # Budgets lie within [grid_lo, grid_hi] <= every model's range, so no
        # extrapolation; left/right=nan surface any accidental out-of-range request.
        interp = np.interp(budgets, x, y, left=np.nan, right=np.nan)
        for budget, slo in zip(budgets, interp):
            rows.append({
                "workload_id": workload_id,
                "pattern": PATTERNS.get(workload_id, ""),
                "server_minute_budget": float(budget),
                "model": model,
                "interpolated_slo_violation_rate": float(slo),
            })

    table = pd.DataFrame(rows)
    # Rank models at each budget: 1 = lowest (best) SLO; ties share a rank.
    table["rank"] = (
        table.groupby("server_minute_budget")["interpolated_slo_violation_rate"]
        .rank(method="min")
        .astype(int)
    )
    return table.sort_values(["server_minute_budget", "rank"]).reset_index(drop=True)


def build_equal_cost_table(sweep_df, workloads, models):
    """Equal-cost table across workloads; workloads with no cost overlap are skipped."""
    frames = []
    skipped = []
    for workload_id in workloads:
        curves = equal_cost_curves(sweep_df, workload_id, models)
        if curves is None:
            skipped.append(workload_id)
        else:
            frames.append(curves)
    if skipped:
        print(f"  no cost overlap (flat/degenerate), skipped: {', '.join(skipped)}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_equal_cost(sweep_df, table, workload_id, output_path):
    """Draw one workload's cost->SLO curves and mark the per-model SLO at one budget."""
    wl_table = table.loc[table["workload_id"].eq(workload_id)]
    if wl_table.empty:
        print(f"  no equal-cost data for {workload_id}; skipping figure")
        return

    sub = sweep_df.loc[
        sweep_df["workload_id"].eq(workload_id)
        & ~sweep_df["model"].isin(EXCLUDE_MODELS)
    ]
    models = [m for m in MODEL_ORDER if m in sub["model"].unique()]

    budgets = sorted(wl_table["server_minute_budget"].unique())
    marked_budget = budgets[len(budgets) // 2]  # middle of the overlap grid

    fig, ax = plt.subplots(figsize=(9, 6))

    # Faint underlying cost->SLO curve per model (the headroom sweep).
    for model in models:
        m = (
            sub.loc[sub["model"].eq(model)]
            .groupby("server_minutes", as_index=False)["slo_violation_rate"]
            .mean()
            .sort_values("server_minutes")
        )
        ax.plot(m["server_minutes"], m["slo_violation_rate"],
                color=COLORS.get(model, "grey"), marker=MARKERS.get(model, "x"),
                linewidth=1.2, alpha=0.5, label=model)

    # Equal-cost line and the per-model SLO read off each curve at that cost.
    ax.axvline(marked_budget, color="black", linestyle="--", linewidth=1.2, alpha=0.7)
    at_budget = wl_table.loc[
        np.isclose(wl_table["server_minute_budget"], marked_budget)
    ].sort_values("rank")
    for _, row in at_budget.iterrows():
        slo = row["interpolated_slo_violation_rate"]
        ax.scatter(marked_budget, slo, color=COLORS.get(row["model"], "grey"),
                   s=90, zorder=5, edgecolor="black", linewidth=0.5)
        ax.annotate(f"  {row['model']}: {slo:.3f} (#{int(row['rank'])})",
                    (marked_budget, slo), fontsize=8, va="center")

    ax.set_xlabel("server-minutes (cost proxy)")
    ax.set_ylabel("SLO violation rate")
    ax.set_title(
        f"Equal-cost comparison ({workload_id}): "
        f"SLO at {marked_budget:.0f} server-minutes"
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    cfg = json.loads(PART3_CONFIG.read_text())
    models = cfg["forecast_models"]
    workloads = cfg["workloads"]

    sweep_df = pd.read_csv(SWEEP_CSV)
    table = build_equal_cost_table(sweep_df, workloads, models)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {OUTPUT_CSV}")

    if not table.empty:
        pd.set_option("display.width", 200)
        print("\n=== Equal-cost SLO by budget ===")
        print(table.to_string(index=False))
        # bursty_01 is the separating case; mark it if present.
        focus = "bursty_01" if "bursty_01" in table["workload_id"].unique() else \
            table["workload_id"].iloc[0]
        plot_equal_cost(sweep_df, table, focus, FIGURE_OUTPUT)


if __name__ == "__main__":
    main()
