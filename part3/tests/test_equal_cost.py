"""Unit tests for part3.src.equal_cost (synthetic sweep frames, no simulator)."""

import unittest

import numpy as np
import pandas as pd

from part3.src.equal_cost import build_equal_cost_table, equal_cost_curves


def _sweep_rows(workload_id, model, costs, slos):
    return pd.DataFrame({
        "workload_id": workload_id,
        "model": model,
        "server_minutes": costs,
        "slo_violation_rate": slos,
    })


class EqualCostCurvesTests(unittest.TestCase):
    def test_crossing_curves_interpolate_and_rank_flips(self):
        # Model A: cheap-and-good at low cost, flat. Model B: steep improvement.
        # They cross, so the rank at equal cost must flip across budgets.
        df = pd.concat([
            _sweep_rows("bursty_01", "linear", [100, 200], [0.40, 0.38]),
            _sweep_rows("bursty_01", "tree", [100, 200], [0.50, 0.20]),
        ], ignore_index=True)

        table = equal_cost_curves(df, "bursty_01", ["linear", "tree"], n_budgets=3)
        self.assertIsNotNone(table)

        # Budgets span the overlap [100, 200]: 100, 150, 200.
        at_100 = table.loc[np.isclose(table["server_minute_budget"], 100.0)]
        at_200 = table.loc[np.isclose(table["server_minute_budget"], 200.0)]

        # At cost 100, linear (0.40) beats tree (0.50).
        self.assertEqual(
            at_100.loc[at_100["model"].eq("linear"), "rank"].iloc[0], 1)
        # At cost 200, tree (0.20) beats linear (0.38) — rank flips.
        self.assertEqual(
            at_200.loc[at_200["model"].eq("tree"), "rank"].iloc[0], 1)

        # Interpolated midpoint for tree at cost 150 is halfway: 0.35.
        at_150_tree = table.loc[
            np.isclose(table["server_minute_budget"], 150.0)
            & table["model"].eq("tree"),
            "interpolated_slo_violation_rate",
        ].iloc[0]
        self.assertAlmostEqual(at_150_tree, 0.35, places=6)

    def test_collapsed_single_cost_returns_none(self):
        # Every headroom maps to the same cost (steady workloads): no curve.
        df = pd.concat([
            _sweep_rows("steady_01", "linear", [4317, 4317, 4317], [0.0, 0.0, 0.0]),
            _sweep_rows("steady_01", "tree", [4317, 4317, 4317], [0.0, 0.0, 0.0]),
        ], ignore_index=True)
        self.assertIsNone(equal_cost_curves(df, "steady_01", ["linear", "tree"]))

    def test_no_overlap_returns_none(self):
        # Model cost ranges do not overlap at all.
        df = pd.concat([
            _sweep_rows("bursty_01", "linear", [100, 200], [0.4, 0.3]),
            _sweep_rows("bursty_01", "tree", [300, 400], [0.5, 0.2]),
        ], ignore_index=True)
        self.assertIsNone(equal_cost_curves(df, "bursty_01", ["linear", "tree"]))

    def test_monotone_envelope_removes_upward_noise(self):
        # SLO should fall with cost but has an upward blip at the middle point.
        df = pd.concat([
            _sweep_rows("bursty_01", "linear", [100, 150, 200], [0.50, 0.55, 0.30]),
            _sweep_rows("bursty_01", "tree", [100, 200], [0.60, 0.40]),
        ], ignore_index=True)
        table = equal_cost_curves(df, "bursty_01", ["linear", "tree"], n_budgets=3)
        lin = table.loc[table["model"].eq("linear")].sort_values(
            "server_minute_budget")["interpolated_slo_violation_rate"].to_numpy()
        # Envelope makes the curve non-increasing across budgets.
        self.assertTrue(np.all(np.diff(lin) <= 1e-9))

    def test_build_table_skips_degenerate_workloads(self):
        df = pd.concat([
            _sweep_rows("steady_01", "linear", [4317, 4317], [0.0, 0.0]),
            _sweep_rows("steady_01", "tree", [4317, 4317], [0.0, 0.0]),
            _sweep_rows("bursty_01", "linear", [100, 200], [0.4, 0.3]),
            _sweep_rows("bursty_01", "tree", [120, 210], [0.5, 0.2]),
        ], ignore_index=True)
        table = build_equal_cost_table(df, ["steady_01", "bursty_01"], ["linear", "tree"])
        self.assertEqual(set(table["workload_id"].unique()), {"bursty_01"})


if __name__ == "__main__":
    unittest.main()
