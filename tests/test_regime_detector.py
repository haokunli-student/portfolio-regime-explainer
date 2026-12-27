"""Unit and integration tests for the Gaussian HMM detector and comparison runner."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import cli  # noqa: E402
from src import config  # noqa: E402
from src.baseline import run_baseline  # noqa: E402
from src.data_loader import load_prices, time_split  # noqa: E402
from src.eval.compare import run_comparison  # noqa: E402
from src.models.regime_detector import (  # noqa: E402
    GaussianHMMParams,
    RegimeDetectorResult,
    align_states,
    fit_regime_detector,
    mixture_var_es,
    normal_cdf,
)

PRESERVED_BASELINE_KEYS = {
    "var_breach_rate",
    "kupiec_lr",
    "kupiec_p_value",
    "pinball_loss_q05",
    "regime_balanced_accuracy",
    "regime_f1_stress",
    "max_drawdown_descriptive",
}
ORIGINAL_BASELINE_JSON_KEYS = PRESERVED_BASELINE_KEYS | {
    "n_obs",
    "expected_breach_rate",
}


@pytest.fixture(scope="module")
def prices_df() -> pd.DataFrame:
    """Load the bundled synthetic dataset once for the module."""
    return load_prices()


@pytest.fixture(scope="module")
def fitted_hmm(prices_df: pd.DataFrame) -> RegimeDetectorResult:
    """Fit the default Gaussian HMM once for read-only assertions."""
    return fit_regime_detector(prices_df, seed=config.SEED)


@pytest.fixture(scope="module")
def comparison_test() -> dict[str, Any]:
    """Run the test-split Baseline vs. HMM comparison once."""
    return run_comparison(split="test")


def test_deterministic_seeding(prices_df: pd.DataFrame, fitted_hmm: RegimeDetectorResult) -> None:
    """Fitting twice with the same seed produces identical parameters and frames."""
    second = fit_regime_detector(prices_df, seed=config.SEED)

    assert np.array_equal(fitted_hmm.params.means, second.params.means)
    assert np.array_equal(fitted_hmm.params.covars, second.params.covars)
    assert np.array_equal(fitted_hmm.params.transmat, second.params.transmat)
    assert fitted_hmm.permutation == second.permutation
    pd.testing.assert_frame_equal(fitted_hmm.frame, second.frame)


def test_no_train_leakage_from_post_train_rows(
    prices_df: pd.DataFrame,
    fitted_hmm: RegimeDetectorResult,
) -> None:
    """Perturbing all rows after TRAIN_END leaves fitted parameters unchanged."""
    perturbed = prices_df.copy()
    mask = perturbed["date"] > pd.Timestamp(config.TRAIN_END)
    rng = np.random.default_rng(999)
    noise = rng.normal(loc=0.0, scale=0.03, size=int(mask.sum()))
    perturbed.loc[mask, "return"] = perturbed.loc[mask, "return"] * 3.0 + noise

    refit = fit_regime_detector(perturbed, seed=config.SEED)
    assert np.array_equal(fitted_hmm.params.means, refit.params.means)
    assert np.array_equal(fitted_hmm.params.covars, refit.params.covars)
    assert np.array_equal(fitted_hmm.params.transmat, refit.params.transmat)
    assert fitted_hmm.params.log_likelihood == refit.params.log_likelihood


def test_causal_one_step_ahead_predictions(
    prices_df: pd.DataFrame,
    fitted_hmm: RegimeDetectorResult,
) -> None:
    """Perturbing returns after 2022-06-30 does not alter earlier predictions."""
    cutoff = pd.Timestamp("2022-06-30")
    perturbed = prices_df.copy()
    mask = perturbed["date"] > cutoff
    rng = np.random.default_rng(1234)
    perturbed.loc[mask, "return"] = perturbed.loc[mask, "return"] * -2.5 + rng.normal(
        0.0, 0.02, size=int(mask.sum())
    )

    refit = fit_regime_detector(perturbed, seed=config.SEED)
    pd.testing.assert_frame_equal(
        fitted_hmm.frame.loc[:cutoff],
        refit.frame.loc[:cutoff],
    )


def test_comparison_uses_exact_embargoed_test_split(
    prices_df: pd.DataFrame,
    comparison_test: dict[str, Any],
) -> None:
    """Comparison matches baseline's embargoed 2022 test index exactly."""
    base_res = run_baseline(prices_df)
    expected_idx = time_split(base_res.frame).test.index
    assert expected_idx.min().strftime("%Y-%m-%d") == "2022-01-10"
    assert len(expected_idx) == 255

    assert comparison_test["period"]["start"] == expected_idx.min().strftime("%Y-%m-%d")
    assert comparison_test["period"]["end"] == expected_idx.max().strftime("%Y-%m-%d")
    assert int(comparison_test["models"]["baseline"]["n_obs"]) == 255
    assert int(comparison_test["models"]["hmm"]["n_obs"]) == 255

    raw_splits = time_split(prices_df)
    all_bdays = pd.DatetimeIndex(sorted(prices_df["date"].unique()))
    gap = int(
        (
            (all_bdays > raw_splits.train["date"].max())
            & (all_bdays < raw_splits.val["date"].min())
        ).sum()
    )
    assert gap >= config.EMBARGO_DAYS


def test_label_alignment_and_stress_probabilities(fitted_hmm: RegimeDetectorResult) -> None:
    """State 1 has higher portfolio vol, swapped states re-align, p_stress in [0, 1]."""
    assert fitted_hmm.stress_portfolio_vol > fitted_hmm.calm_portfolio_vol
    assert fitted_hmm.train_label_agreement > 0.5
    assert ((fitted_hmm.frame["p_stress"] >= 0.0) & (fitted_hmm.frame["p_stress"] <= 1.0)).all()

    p = fitted_hmm.params
    swapped = GaussianHMMParams(
        startprob=p.startprob[[1, 0]],
        transmat=p.transmat[np.ix_([1, 0], [1, 0])],
        means=p.means[[1, 0]],
        covars=p.covars[[1, 0]],
        log_likelihood=p.log_likelihood,
        n_iter=p.n_iter,
        converged=p.converged,
    )
    weights = np.full(p.means.shape[1], 1.0 / p.means.shape[1], dtype="float64")
    restored, perm = align_states(swapped, weights=weights)
    assert perm == (1, 0)
    assert np.array_equal(restored.means, p.means)
    assert np.array_equal(restored.covars, p.covars)
    assert np.array_equal(restored.transmat, p.transmat)


def test_mixture_var_es_single_component_and_tail_consistency() -> None:
    """Single-component Gaussian mixture matches analytic 5% quantile and ES < VaR."""
    mean_val = 0.001
    std_val = 0.015
    pi = np.array([[1.0, 0.0], [0.6, 0.4]], dtype="float64")
    means = np.array([mean_val, -0.002], dtype="float64")
    stds = np.array([std_val, 0.030], dtype="float64")

    var_arr, es_arr = mixture_var_es(pi=pi, means=means, stds=stds, alpha=0.95)
    analytic_var = mean_val - 1.6448536269514722 * std_val
    assert math.isclose(float(var_arr[0]), analytic_var, abs_tol=1e-6)

    for row_idx in range(pi.shape[0]):
        z = (var_arr[row_idx] - means) / stds
        cdf_at_var = float(np.sum(pi[row_idx] * normal_cdf(z)))
        assert math.isclose(cdf_at_var, 0.05, abs_tol=1e-6)
        assert es_arr[row_idx] < var_arr[row_idx]


def test_cli_compare_exports_all_reports_without_breaking_baseline(tmp_path: Path) -> None:
    """CLI --compare exports 4 files while keeping baseline JSON keys/values identical."""
    base_only_dir = tmp_path / "base_only"
    compare_dir = tmp_path / "with_compare"

    assert cli(["--cli", "--split", "test", "--out", str(base_only_dir)]) == 0
    assert cli(["--cli", "--split", "test", "--compare", "--out", str(compare_dir)]) == 0

    for fname in (
        "baseline_report.json",
        "baseline_report.md",
        "comparison_report.json",
        "comparison_report.md",
    ):
        assert (compare_dir / fname).exists(), f"Missing exported file: {fname}"

    base_only_json = json.loads((base_only_dir / "baseline_report.json").read_text("utf-8"))
    base_cmp_json = json.loads((compare_dir / "baseline_report.json").read_text("utf-8"))
    assert set(base_cmp_json["metrics"].keys()) == ORIGINAL_BASELINE_JSON_KEYS
    assert base_cmp_json["metrics"] == base_only_json["metrics"]

    comp_json = json.loads((compare_dir / "comparison_report.json").read_text("utf-8"))
    for model_key in ("baseline", "hmm"):
        model_metrics = comp_json["models"][model_key]
        assert PRESERVED_BASELINE_KEYS.issubset(model_metrics.keys())
        for metric_name, val in model_metrics.items():
            if metric_name == "mean_detection_lag_days" and val is None:
                continue
            assert isinstance(val, (int, float)) and math.isfinite(val), (
                f"{model_key}.{metric_name} is not finite: {val!r}"
            )

    comp_md = (compare_dir / "comparison_report.md").read_text("utf-8")
    assert "Limitations, Failure Modes & Stress Caveats" in comp_md
    assert config.DISCLAIMER_SHORT in comp_md
