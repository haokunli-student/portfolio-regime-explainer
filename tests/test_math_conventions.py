"""Cross-check tests verifying risk/regime math against standard finance conventions.

Validates exact numerical agreement with standard open-source definitions
(e.g., ``quantstats`` wealth-curve drawdown and ``arch`` Kupiec POF test)
without adding external dependencies to ``requirements.txt``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import rolling_historical_var_es  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    balanced_accuracy,
    brier_score,
    f1_score,
    kupiec_pof,
    max_drawdown,
    pinball_loss,
    regime_switch_diagnostics,
)


def test_max_drawdown_matches_quantstats_convention() -> None:
    """Matches (cumprod(1+r) / cummax(cumprod(1+r)) - 1).min() including edge cases."""
    # All-positive returns -> 0.0 drawdown
    pos = np.array([0.01, 0.02, 0.005, 0.03], dtype="float64")
    assert max_drawdown(pos) == 0.0

    # Single-day -10% shock -> -0.10
    assert math.isclose(max_drawdown(np.array([-0.10])), -0.10, abs_tol=1e-12)

    # Drawdown followed by full recovery preserves trough magnitude
    series = np.array([0.10, -0.20, -0.10, 0.50, 0.10], dtype="float64")
    wealth = np.cumprod(1.0 + series)
    running_max = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    expected = float(np.min(wealth / running_max - 1.0))
    assert math.isclose(max_drawdown(series), expected, abs_tol=1e-12)
    assert math.isclose(max_drawdown(series), -0.28, abs_tol=1e-12)


def test_kupiec_pof_matches_arch_likelihood_ratio_and_boundaries() -> None:
    """Matches exact -2 * (ll_0 - ll_1) formula and handles 0/n breach boundaries."""
    # Exact nominal rate: 5 breaches out of 100 at alpha=0.95 -> LR=0, p=1
    exact = kupiec_pof(breaches=5, n=100, alpha=0.95)
    assert math.isclose(exact["lr"], 0.0, abs_tol=1e-12)
    assert math.isclose(exact["p_value"], 1.0, abs_tol=1e-12)

    # Hand-checked interior case: 17 / 255 at alpha=0.95
    x, n, p = 17, 255, 0.05
    p_hat = x / n
    ll0 = x * math.log(p) + (n - x) * math.log(1.0 - p)
    ll1 = x * math.log(p_hat) + (n - x) * math.log(1.0 - p_hat)
    expected_lr = -2.0 * (ll0 - ll1)
    expected_p = math.erfc(math.sqrt(expected_lr / 2.0))
    res = kupiec_pof(breaches=x, n=n, alpha=0.95)
    assert math.isclose(res["lr"], expected_lr, abs_tol=1e-12)
    assert math.isclose(res["p_value"], expected_p, abs_tol=1e-12)

    # Boundary cases: 0 and n breaches remain finite and bounded
    for b in (0, 20):
        bnd = kupiec_pof(breaches=b, n=20, alpha=0.95)
        assert math.isfinite(bnd["lr"]) and bnd["lr"] >= 0.0
        assert 0.0 <= bnd["p_value"] <= 1.0


def test_pinball_loss_asymmetry_and_exact_tick_formula() -> None:
    """Matches max(q*e, (q-1)*e) with 19x under-coverage penalty at q=0.05."""
    r = np.array([-0.03, -0.01, 0.00, 0.02, -0.02], dtype="float64")
    qf = np.array([-0.02, -0.02, -0.02, -0.02, -0.02], dtype="float64")
    q = 0.05

    tick = np.maximum(q * (r - qf), (q - 1.0) * (r - qf))
    assert math.isclose(pinball_loss(r, qf, q=q), float(np.mean(tick)), abs_tol=1e-12)
    assert pinball_loss(qf, qf, q=q) == 0.0

    under = pinball_loss(np.array([-0.01]), np.array([0.0]), q=q)
    over = pinball_loss(np.array([0.01]), np.array([0.0]), q=q)
    assert math.isclose(under / over, (1.0 - q) / q, abs_tol=1e-12)


def test_rolling_historical_var_es_lag_and_tail_consistency() -> None:
    """Verifies strict 1-day lag, ES <= VaR, and agreement with manual NumPy tail mean."""
    rng = np.random.default_rng(101)
    idx = pd.bdate_range("2022-01-03", periods=90)
    rets = pd.Series(rng.normal(0.0, 0.015, size=len(idx)), index=idx)

    out = rolling_historical_var_es(rets, window=20, alpha=0.95)
    valid = out.dropna()
    assert not valid.empty
    assert (valid["es"] <= valid["var"] + 1e-15).all()

    # Check exact manual calculation at position 25 (uses positions 5..24)
    win = rets.iloc[5:25].to_numpy(dtype="float64")
    expected_var = float(np.quantile(win, 0.05))
    expected_es = float(np.mean(win[win <= expected_var]))
    assert math.isclose(float(out["var"].iloc[25]), expected_var, abs_tol=1e-12)
    assert math.isclose(float(out["es"].iloc[25]), expected_es, abs_tol=1e-12)

    # Perturbing day t must not alter day t's VaR or ES
    rets_pert = rets.copy()
    rets_pert.iloc[25] = -0.50
    out_pert = rolling_historical_var_es(rets_pert, window=20, alpha=0.95)
    assert float(out_pert["var"].iloc[25]) == float(out["var"].iloc[25])
    assert float(out_pert["es"].iloc[25]) == float(out["es"].iloc[25])


def test_classification_and_switch_edge_cases() -> None:
    """Verifies single-class, zero-positive, perfect, and constant-prediction edge cases."""
    y_all_calm = np.zeros(10, dtype="int64")
    assert balanced_accuracy(y_all_calm, y_all_calm) == 1.0
    assert f1_score(y_all_calm, y_all_calm, positive=1) == 0.0
    assert brier_score(y_all_calm, np.zeros(10)) == 0.0
    assert brier_score(y_all_calm, np.ones(10)) == 1.0

    diag_none = regime_switch_diagnostics(y_all_calm, y_all_calm)
    assert diag_none["stress_onsets"] == 0.0
    assert diag_none["onsets_detected"] == 0.0
    assert diag_none["mean_detection_lag_days"] is None
    assert diag_none["switch_rate_pred"] == 0.0

    yt = np.array([0, 0, 1, 1, 1, 0, 1, 1], dtype="int64")
    yp = np.array([0, 0, 0, 1, 1, 0, 0, 0], dtype="int64")
    diag = regime_switch_diagnostics(yt, yp)
    assert diag["stress_onsets"] == 2.0
    assert diag["onsets_detected"] == 1.0
    assert diag["mean_detection_lag_days"] == 1.0
    assert math.isclose(balanced_accuracy(yt, yt), 1.0, abs_tol=1e-12)
    assert math.isclose(f1_score(yt, yt, positive=1), 1.0, abs_tol=1e-12)
