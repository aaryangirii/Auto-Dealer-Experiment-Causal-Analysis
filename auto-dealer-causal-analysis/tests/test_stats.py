"""Unit tests for the statistical helpers. Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiment_stats as es  # noqa: E402
import did  # noqa: E402


def test_power_formula_matches_statsmodels():
    for p, m in [(0.17, -0.125), (0.10, -0.2), (0.3, 0.1)]:
        assert abs(es.n_per_arm_proportion(p, m) - es.n_per_arm_proportion_formula(p, m)) / es.n_per_arm_proportion_formula(p, m) < 0.02


def test_power_textbook_value():
    # 10% -> 12% at alpha .05 / power .8 needs ~3,840 per arm
    assert 3800 <= es.n_per_arm_proportion_formula(0.10, 0.20) <= 3900


def test_srm_detects_imbalance_and_passes_balanced():
    assert es.srm_test(pd.Series([5000, 5000]))["p_value"] > 0.5
    assert es.srm_test(pd.Series([5808, 5187]))["srm_detected (p<0.001)"]


def test_welch_ci_covers_truth_and_bootstrap_agrees():
    rng = np.random.default_rng(0)
    c, t = rng.binomial(1, 0.16, 8000), rng.binomial(1, 0.13, 8000)
    w = es.welch_diff(t, c)
    assert w["ci_low"] < -0.03 < w["ci_high"]
    b = es.bootstrap_diff(t, c, n_boot=1000, seed=1)
    assert abs(b["ci_low"] - w["ci_low"]) < 0.004 and abs(b["ci_high"] - w["ci_high"]) < 0.004


def test_cuped_reduces_variance_by_rho_squared_and_stays_unbiased():
    rng = np.random.default_rng(1)
    n = 20000
    x = rng.normal(0, 1, n)
    T = rng.integers(0, 2, n)
    y = 0.8 * x + rng.normal(0, 0.6, n) + 0.1 * T
    y_adj, theta, vr = es.cuped(y, x)
    assert abs(theta - 0.8) < 0.03
    assert abs(vr - np.corrcoef(x, y)[0, 1] ** 2) < 0.01
    d = es.welch_diff(y_adj[T == 1], y_adj[T == 0])
    assert d["ci_low"] < 0.1 < d["ci_high"]


def test_twfe_recovers_known_effect():
    rng = np.random.default_rng(3)
    rows = []
    months = pd.period_range("2024-01", "2025-12", freq="M")
    for d in range(1, 19):
        a = rng.normal(0, 0.02)
        for i, m in enumerate(months):
            treated = int(d <= 9)
            post = int(i >= 18)
            rows.append({"dealer_id": f"D{d:02d}", "month": m, "treated": treated, "post": post,
                         "D": treated * post, "n_repair": 300,
                         "y": 0.15 + a + 0.03 * np.sin(i / 2) - 0.02 * treated * post + rng.normal(0, 0.005)})
    p = pd.DataFrame(rows)
    r = did.twfe(p, "y", n_boot=199)
    assert r["ci_low"] < -0.02 < r["ci_high"]
    assert r["wcb_ci_low"] < -0.02 < r["wcb_ci_high"]
