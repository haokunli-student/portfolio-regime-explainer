"""Unit and leakage tests for probability calibration and transition persistence diagnostics."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config  # noqa: E402
from src.data_loader import load_prices  # noqa: E402
from src.eval.compare import run_comparison  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    expected_calibration_error,
    transition_persistence_summary,
)
from src.models.regime_detector import fit_regime_detector  # noqa: E402


def test_expected_calibration_error_bounds_and_extremes() -> None:
    """ECE is 0.0 when perfectly calibrated, 1.0 when inverted, and bounded in [0, 1]."""
    y = np.array([0, 0, 1, 1], dtype="int64")
    assert math.isclose(expected_calibration_error(y, y.astype("float64"), n_bins=5), 0.0, abs_tol=1e-12)
    assert math.isclose(
        expected_calibration_error(y, (1 - y).astype("float64"), n_bins=5),
        1.0,
        abs_tol=1e-12,
    )

    rng = np.random.default_rng(77)
    y_rand = rng.integers(0, 2, size=200)
    p_rand = rng.random(200)
    ece = expected_calibration_error(y_rand, p_rand, n_bins=5)
    assert 0.0 <= ece <= 1.0


def test_transition_persistence_summary_exact_markov_math() -> None:
    """Exact implied durations and stationary stress share for a known 2x2 matrix."""
    transmat = np.array([[0.98, 0.02], [0.10, 0.90]], dtype="float64")
    summary = transition_persistence_summary(transmat)

    assert math.isclose(summary["p_stay_calm"], 0.98, abs_tol=1e-12)
    assert math.isclose(summary["p_stay_stress"], 0.90, abs_tol=1e-12)
    assert math.isclose(summary["expected_calm_duration_days"], 50.0, abs_tol=1e-12)
    assert math.isclose(summary["expected_stress_duration_days"], 10.0, abs_tol=1e-12)
    assert math.isclose(summary["stationary_stress_share"], 1.0 / 6.0, abs_tol=1e-12)


def test_comparison_hmm_diagnostics_deterministic_and_leak_free() -> None:
    """Comparison hmm_diagnostics are deterministic, finite, and unaffected post-TRAIN_END."""
    comp_a = run_comparison(split="test")
    comp_b = run_comparison(split="test")

    diag_a = comp_a["hmm_diagnostics"]
    diag_b = comp_b["hmm_diagnostics"]
    assert json.dumps(diag_a, sort_keys=True) == json.dumps(diag_b, sort_keys=True)

    assert 0.0 <= diag_a["brier_p_stress"] <= 1.0
    assert 0.0 <= diag_a["ece_p_stress_5bin"] <= 1.0
    for val in diag_a["transition_persistence"].values():
        assert math.isfinite(val)

    # Perturbing all rows after TRAIN_END must leave fitted transition persistence identical.
    prices = load_prices()
    perturbed = prices.copy()
    mask = perturbed["date"] > pd.Timestamp(config.TRAIN_END)
    rng = np.random.default_rng(2027)
    perturbed.loc[mask, "return"] = (
        perturbed.loc[mask, "return"] * 3.0 + rng.normal(0.0, 0.03, size=int(mask.sum()))
    )
    orig_pers = transition_persistence_summary(fit_regime_detector(prices).params.transmat)
    pert_pers = transition_persistence_summary(fit_regime_detector(perturbed).params.transmat)
    assert orig_pers == pert_pers
