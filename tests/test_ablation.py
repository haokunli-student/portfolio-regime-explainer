"""Tests for HMM v2 optimization, stability audit, and leakage-free ablation."""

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
from src.eval.ablation import run_ablation, run_seed_audit, run_selection  # noqa: E402
from src.eval.compare import run_comparison  # noqa: E402
from src.models.regime_detector import apply_hysteresis, fit_regime_detector  # noqa: E402


@pytest.fixture(scope="module")
def prices_df() -> pd.DataFrame:
    """Load the bundled synthetic dataset once per module."""
    return load_prices()


@pytest.fixture(scope="module")
def ablation_no_audit(prices_df: pd.DataFrame) -> dict[str, Any]:
    """Run deterministic ablation without the full 5-seed audit once."""
    return run_ablation(prices_df, include_audit=False)


def test_v1_and_baseline_metrics_unchanged() -> None:
    """Default HMM v1 and baseline metrics match Day 3–6 results exactly."""
    comp = run_comparison(split="test")
    base = comp["models"]["baseline"]
    hmm = comp["models"]["hmm"]

    assert round(float(base["var_breach_rate"]), 4) == 0.0667
    assert round(float(base["kupiec_p_value"]), 4) == 0.2442
    assert round(float(base["regime_balanced_accuracy"]), 4) == 0.8774
    assert round(float(base["regime_f1_stress"]), 4) == 0.7273

    assert round(float(hmm["var_breach_rate"]), 4) == 0.0431
    assert round(float(hmm["kupiec_p_value"]), 4) == 0.6070
    assert round(float(hmm["regime_f1_stress"]), 4) == 0.8172
    assert round(float(hmm["switch_rate_pred"]), 4) == 0.0354
    assert round(float(hmm["mean_detection_lag_days"]), 2) == 1.33


def test_apply_hysteresis_equivalence_and_holding() -> None:
    """Equal thresholds match p > 0.5; unequal thresholds hold the stress state."""
    rng = np.random.default_rng(7)
    probs = rng.random(50)
    assert np.array_equal(
        apply_hysteresis(probs, threshold_on=0.5, threshold_off=0.5),
        (probs > 0.5).astype("int64"),
    )

    seq = np.array([0.2, 0.45, 0.55, 0.40, 0.31, 0.30, 0.45, 0.51], dtype="float64")
    expected = np.array([0, 0, 1, 1, 1, 0, 0, 1], dtype="int64")
    assert np.array_equal(
        apply_hysteresis(seq, threshold_on=0.5, threshold_off=0.3),
        expected,
    )


def test_defaults_preserve_v1_params(prices_df: pd.DataFrame) -> None:
    """Explicit v1 keyword arguments match default fit_regime_detector bit-for-bit."""
    default_res = fit_regime_detector(prices_df)
    explicit_res = fit_regime_detector(
        prices_df,
        trans_pseudocount=0.0,
        init_strategy="quantile",
    )
    assert np.array_equal(default_res.params.means, explicit_res.params.means)
    assert np.array_equal(default_res.params.covars, explicit_res.params.covars)
    assert np.array_equal(default_res.params.transmat, explicit_res.params.transmat)
    assert default_res.permutation == explicit_res.permutation


def test_no_test_leakage_in_selection(
    prices_df: pd.DataFrame,
    ablation_no_audit: dict[str, Any],
) -> None:
    """Perturbing all rows after VAL_END leaves selection and validation unchanged."""
    base_res = run_baseline(prices_df)
    val_index = pd.DatetimeIndex(time_split(base_res.frame).val.index)

    perturbed = prices_df.copy()
    mask = perturbed["date"] > pd.Timestamp(config.VAL_END)
    rng = np.random.default_rng(2026)
    perturbed.loc[mask, "return"] = (
        perturbed.loc[mask, "return"] * 3.0
        + rng.normal(0.0, 0.03, size=int(mask.sum()))
    )

    sel_orig, rows_orig = run_selection(prices_df, val_index=val_index)
    sel_pert, rows_pert = run_selection(perturbed, val_index=val_index)

    assert sel_orig == sel_pert
    assert sel_orig == ablation_no_audit["selected_config"]
    assert json.dumps(rows_orig, sort_keys=True) == json.dumps(rows_pert, sort_keys=True)


def test_no_val_test_leakage_in_smoothed_fit(prices_df: pd.DataFrame) -> None:
    """Perturbing rows after TRAIN_END leaves (reg=1e-4, kappa=50) params identical."""
    perturbed = prices_df.copy()
    mask = perturbed["date"] > pd.Timestamp(config.TRAIN_END)
    rng = np.random.default_rng(555)
    perturbed.loc[mask, "return"] = (
        perturbed.loc[mask, "return"] * -2.0
        + rng.normal(0.0, 0.025, size=int(mask.sum()))
    )

    orig = fit_regime_detector(prices_df, reg_covar=1e-4, trans_pseudocount=50.0)
    pert = fit_regime_detector(perturbed, reg_covar=1e-4, trans_pseudocount=50.0)
    assert np.array_equal(orig.params.means, pert.params.means)
    assert np.array_equal(orig.params.covars, pert.params.covars)
    assert np.array_equal(orig.params.transmat, pert.params.transmat)


def test_deterministic_ablation_and_seed_audit(
    prices_df: pd.DataFrame,
    ablation_no_audit: dict[str, Any],
) -> None:
    """Ablation and seed audit serialize identically across repeated runs."""
    second_abl = run_ablation(prices_df, include_audit=False)
    assert json.dumps(ablation_no_audit, sort_keys=True) == json.dumps(
        second_abl, sort_keys=True
    )

    audit_a = run_seed_audit(prices_df, seeds=(7, 42))
    audit_b = run_seed_audit(prices_df, seeds=(7, 42))
    assert json.dumps(audit_a, sort_keys=True) == json.dumps(audit_b, sort_keys=True)


def test_full_seed_audit_sanity(prices_df: pd.DataFrame) -> None:
    """Full 5-seed audit produces finite LLs, valid consistencies, ordered vols."""
    audit = run_seed_audit(prices_df)
    for strategy in ("quantile", "random"):
        payload = audit["strategies"][strategy]
        assert len(payload["runs"]) == 5
        for run in payload["runs"]:
            assert math.isfinite(run["log_likelihood"])
            assert 0.0 <= run["label_consistency_vs_seed42"] <= 1.0
    assert audit["strategies"]["quantile"]["summary"]["all_stress_vol_gt_calm"] is True


def test_ablation_test_index_and_decision(ablation_no_audit: dict[str, Any]) -> None:
    """All three models share the 255-day 2022 test split and a valid verdict."""
    assert ablation_no_audit["period"]["start"] == "2022-01-10"
    for model_key in ("baseline", "hmm_v1", "hmm_v2"):
        assert int(ablation_no_audit["test"][model_key]["n_obs"]) == 255

    decision = ablation_no_audit["decision"]
    assert isinstance(decision["verdict"], str) and len(decision["verdict"]) > 0
    assert isinstance(decision["keep_v2"], bool)


def test_cli_compare_writes_all_six_reports(tmp_path: Path) -> None:
    """CLI --compare exports baseline, comparison, and ablation reports cleanly."""
    base_dir = tmp_path / "base_only"
    cmp_dir = tmp_path / "full_cmp"

    assert cli(["--cli", "--split", "test", "--out", str(base_dir)]) == 0
    assert cli(["--cli", "--split", "test", "--compare", "--out", str(cmp_dir)]) == 0

    for fname in (
        "baseline_report.json",
        "baseline_report.md",
        "comparison_report.json",
        "comparison_report.md",
        "ablation_report.json",
        "ablation_report.md",
    ):
        assert (cmp_dir / fname).exists(), f"Missing report: {fname}"

    base_only = json.loads((base_dir / "baseline_report.json").read_text("utf-8"))
    base_cmp = json.loads((cmp_dir / "baseline_report.json").read_text("utf-8"))
    assert base_only["metrics"] == base_cmp["metrics"]

    abl_md = (cmp_dir / "ablation_report.md").read_text("utf-8")
    assert "HMM v2" in abl_md
    assert "Limitations, Failure Modes & Stress Caveats" in abl_md
    assert config.DISCLAIMER_SHORT in abl_md
