"""Side-by-side comparison runner for Baseline vs. Gaussian HMM on embargoed splits.

Evaluates both models on the exact same business-day evaluation index derived
from ``time_split(baseline.frame)`` so all VaR calibration, regime detection,
switching turnover, and lag diagnostics are directly comparable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src import config
from src.baseline import run_baseline
from src.data_loader import load_prices, time_split
from src.eval.metrics import (
    brier_score,
    evaluate,
    expected_calibration_error,
    regime_switch_diagnostics,
    transition_persistence_summary,
)
from src.models.regime_detector import fit_regime_detector

SplitName = Literal["val", "test"]


def _format_metric(value: float | None, fmt: str) -> str:
    """Format numeric metric values safely, rendering ``None`` as ``n/a``."""
    if value is None:
        return "n/a"
    return format(value, fmt)


def failure_mode_notes(report: dict[str, Any]) -> list[str]:
    """Generate honest, data-grounded failure-mode and caveat notes from results.

    Args:
        report: Comparison report dictionary produced by :func:`run_comparison`.

    Returns:
        List of concise limitation statements citing the observed evaluation numbers.
    """
    base = report["models"]["baseline"]
    hmm = report["models"]["hmm"]
    n_obs = int(base["n_obs"])
    expected_rate = float(base["expected_breach_rate"])
    expected_breaches = n_obs * expected_rate
    base_breaches = int(round(base["var_breach_rate"] * n_obs))
    hmm_breaches = int(round(hmm["var_breach_rate"] * n_obs))

    base_p = float(base["kupiec_p_value"])
    hmm_p = float(hmm["kupiec_p_value"])
    base_rej = "rejects" if base_p < 0.05 else "does not reject"
    hmm_rej = "rejects" if hmm_p < 0.05 else "does not reject"

    base_onsets = int(base["stress_onsets"])
    base_det = int(base["onsets_detected"])
    base_missed = base_onsets - base_det
    hmm_onsets = int(hmm["stress_onsets"])
    hmm_det = int(hmm["onsets_detected"])
    hmm_missed = hmm_onsets - hmm_det
    base_lag = _format_metric(base["mean_detection_lag_days"], ".2f")
    hmm_lag = _format_metric(hmm["mean_detection_lag_days"], ".2f")

    agree = float(report["hmm_fit"]["train_label_agreement"])

    return [
        (
            f"**VaR breach rate vs. nominal {expected_rate:.0%}:** On `n_obs = {n_obs}` days "
            f"(expected `{expected_breaches:.2f}` breaches), the baseline recorded "
            f"`{base_breaches}` breaches (`{base['var_breach_rate']:.4f}`, Kupiec "
            f"`p = {base_p:.4f}`, {base_rej} at 5%) and the HMM recorded `{hmm_breaches}` "
            f"breaches (`{hmm['var_breach_rate']:.4f}`, Kupiec `p = {hmm_p:.4f}`, "
            f"{hmm_rej} at 5%). Even when Kupiec POF does not reject at 5%, the test has "
            "limited statistical power over ~255 business days; observed under-coverage "
            "means tail risk was understated during stress rather than providing any "
            "return guarantee or protective claim."
        ),
        (
            "**Regime-switching lag & missed onsets:** Both detectors use `t - 1` "
            "information only (no Viterbi or smoothed posteriors), so they react after a "
            f"stress episode begins. Baseline detected `{base_det}/{base_onsets}` stress "
            f"onsets (missed `{base_missed}`, mean lag `{base_lag}` days); HMM detected "
            f"`{hmm_det}/{hmm_onsets}` onsets (missed `{hmm_missed}`, mean lag "
            f"`{hmm_lag}` days)."
        ),
        (
            "**Label-alignment ambiguity:** HMM states are ordered unsupervisedly by "
            "ascending portfolio variance (`index 1 = stress`). If two states have similar "
            "volatilities or when `K > 2`, variance ordering can become ambiguous and flip "
            "labels across seeds. Post-hoc training label agreement "
            f"(`{agree:.4f}`) is reported strictly as a diagnostic and is never used for "
            "fitting or alignment."
        ),
        (
            "**Synthetic-data & specification bias:** Data are drawn from a known 2-state "
            "conditionally Gaussian Markov chain (`K = 2`). Because the Gaussian HMM is "
            "correctly specified for this synthetic generator, its metrics may appear more "
            "favorable than on real markets with fat tails, jumps, skewness, gradual "
            "transitions, liquidity dry-ups, and structural breaks. No real-data "
            "out-of-time check has been run yet."
        ),
        (
            "**Single seed & single split:** All results come from one fixed seed "
            f"(`PRE_SEED={report['seed']}`) and one chronological test split without "
            "bootstrap confidence intervals or multi-seed variance bands. Treat differences "
            "as illustrative educational diagnostics, not definitive performance rankings."
        ),
    ]


def run_comparison(split: SplitName = "test") -> dict[str, Any]:
    """Compare deterministic baselines against the frozen Gaussian HMM.

    Both models are evaluated on the exact same embargoed date index taken from
    ``time_split(baseline.frame)``.

    Args:
        split: Evaluation window (``"val"`` or ``"test"``).

    Returns:
        JSON-serializable comparison report dictionary.
    """
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}.")

    prices = load_prices()
    baseline = run_baseline(prices)
    hmm_res = fit_regime_detector(prices, seed=config.SEED)

    base_splits = time_split(baseline.frame)
    base_eval = base_splits.val if split == "val" else base_splits.test
    assert isinstance(base_eval, pd.DataFrame)
    if base_eval.empty:
        raise ValueError(f"Baseline split '{split}' is empty after warmup and embargo.")

    eval_index = base_eval.index
    hmm_eval = hmm_res.frame.reindex(eval_index)
    assert hmm_eval.index.equals(eval_index), "Evaluation index mismatch between models."
    if hmm_eval.isna().any().any():
        raise ValueError("Aligned HMM evaluation frame contains unexpected NaN values.")

    base_metrics: dict[str, float | None] = {
        **evaluate(base_eval, alpha=config.VAR_ALPHA),
        **regime_switch_diagnostics(base_eval["regime_true"], base_eval["regime_pred"]),
    }
    hmm_metrics: dict[str, float | None] = {
        **evaluate(hmm_eval, alpha=config.VAR_ALPHA),
        **regime_switch_diagnostics(hmm_eval["regime_true"], hmm_eval["regime_pred"]),
    }
    hmm_diagnostics: dict[str, Any] = {
        "brier_p_stress": brier_score(hmm_eval["regime_true"], hmm_eval["p_stress"]),
        "ece_p_stress_5bin": expected_calibration_error(
            hmm_eval["regime_true"], hmm_eval["p_stress"], n_bins=5
        ),
        "transition_persistence": transition_persistence_summary(hmm_res.params.transmat),
    }

    start_str = eval_index.min().strftime("%Y-%m-%d")
    end_str = eval_index.max().strftime("%Y-%m-%d")

    report: dict[str, Any] = {
        "project": "Portfolio Regime Explainer",
        "split": split,
        "period": {"start": start_str, "end": end_str},
        "embargo_days": config.EMBARGO_DAYS,
        "seed": config.SEED,
        "model_descriptions": {
            "baseline": (
                f"Equal-weight portfolio; rolling {config.VAR_WINDOW}-day historical "
                f"VaR/ES at {int(config.VAR_ALPHA * 100)}% confidence (1-day lag); "
                f"rolling {config.REGIME_VOL_WINDOW}-day volatility threshold classifier "
                f"(threshold={baseline.threshold:.6f}, fitted on train split at "
                f"{int(config.REGIME_VOL_QUANTILE * 100)}th percentile)."
            ),
            "hmm": (
                f"{config.HMM_N_STATES}-state full-covariance multivariate Gaussian HMM "
                "on 4 asset returns fitted strictly on the train split via Baum-Welch EM "
                f"(n_init={config.HMM_N_INIT}, max_iter={config.HMM_MAX_ITER}, "
                f"tol={config.HMM_TOL}); one-step-ahead predictive probabilities "
                "P(s_t | x_0..x_{t-1}) with no Viterbi/smoothing; mixture VaR/ES at "
                f"{int(config.VAR_ALPHA * 100)}% confidence."
            ),
        },
        "hmm_fit": {
            "log_likelihood": float(hmm_res.params.log_likelihood),
            "n_iter": int(hmm_res.params.n_iter),
            "converged": bool(hmm_res.params.converged),
            "permutation": list(hmm_res.permutation),
            "train_label_agreement_diagnostic": float(hmm_res.train_label_agreement),
            "train_label_agreement": float(hmm_res.train_label_agreement),
            "calm_portfolio_vol": float(hmm_res.calm_portfolio_vol),
            "stress_portfolio_vol": float(hmm_res.stress_portfolio_vol),
            "transmat": hmm_res.params.transmat.tolist(),
        },
        "models": {
            "baseline": base_metrics,
            "hmm": hmm_metrics,
        },
        "hmm_diagnostics": hmm_diagnostics,
        "assumptions": [
            "Synthetic, seeded multi-asset daily returns (not real market data).",
            "Equal-weight portfolio rebalanced daily with no drift.",
            "Both models use strictly lagged (t - 1) information with no look-ahead.",
            "No transaction costs, taxes, slippage, dividends, or liquidity constraints.",
            "Same embargoed evaluation dates for both models (no refitting on val/test).",
        ],
        "disclaimer": config.DISCLAIMER_SHORT,
    }
    report["limitations"] = failure_mode_notes(report)
    return report


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a side-by-side Baseline vs. Gaussian HMM comparison in Markdown.

    Args:
        report: Comparison report dictionary produced by :func:`run_comparison`.

    Returns:
        Formatted Markdown string.
    """
    base = report["models"]["baseline"]
    hmm = report["models"]["hmm"]
    hmm_fit = report["hmm_fit"]

    rows: list[tuple[str, str]] = [
        ("n_obs", ".0f"),
        ("var_breach_rate", ".4f"),
        ("expected_breach_rate", ".4f"),
        ("kupiec_lr", ".4f"),
        ("kupiec_p_value", ".4f"),
        ("pinball_loss_q05", ".6f"),
        ("regime_balanced_accuracy", ".4f"),
        ("regime_f1_stress", ".4f"),
        ("max_drawdown_descriptive", ".4f"),
        ("true_switches", ".0f"),
        ("pred_switches", ".0f"),
        ("switch_rate_pred", ".4f"),
        ("stress_onsets", ".0f"),
        ("onsets_detected", ".0f"),
        ("mean_detection_lag_days", ".2f"),
    ]

    lines = [
        "# Baseline vs. Gaussian HMM Comparison Report",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
        "",
        f"- **Split:** `{report['split']}`",
        f"- **Evaluated period:** `{report['period']['start']}` to `{report['period']['end']}`",
        f"- **Embargo days:** `{report['embargo_days']}`",
        f"- **Seed:** `{report['seed']}`",
        f"- **Baseline:** {report['model_descriptions']['baseline']}",
        f"- **Gaussian HMM:** {report['model_descriptions']['hmm']}",
        "",
        "## Metrics Comparison",
        "",
        "| Metric | Baseline | Gaussian HMM |",
        "| :--- | ---: | ---: |",
    ]
    for key, fmt in rows:
        b_val = _format_metric(base.get(key), fmt)
        h_val = _format_metric(hmm.get(key), fmt)
        lines.append(f"| `{key}` | `{b_val}` | `{h_val}` |")

    lines.extend(
        [
            "",
            "## Gaussian HMM Fit Summary (Training Split Only)",
            "",
            f"- **Converged:** `{hmm_fit['converged']}` (iterations: `{hmm_fit['n_iter']}`)",
            f"- **Train log-likelihood:** `{hmm_fit['log_likelihood']:.2f}`",
            f"- **Variance-sorted permutation:** `{hmm_fit['permutation']}`",
            f"- **Calm portfolio daily vol:** `{hmm_fit['calm_portfolio_vol']:.6f}`",
            f"- **Stress portfolio daily vol:** `{hmm_fit['stress_portfolio_vol']:.6f}`",
            (
                "- **Train label agreement (diagnostic only):** "
                f"`{hmm_fit['train_label_agreement']:.4f}`"
            ),
            "",
        ]
    )

    diag = report.get("hmm_diagnostics")
    if diag is not None:
        pers = diag["transition_persistence"]
        lines.extend(
            [
                "## Probability Calibration & Transition Persistence (HMM v1)",
                "",
                "| Diagnostic | Value | Interpretation |",
                "| :--- | ---: | :--- |",
                f"| `brier_p_stress` | `{diag['brier_p_stress']:.4f}` | Mean squared error of predictive `P(stress)` (lower is better) |",
                f"| `ece_p_stress_5bin` | `{diag['ece_p_stress_5bin']:.4f}` | 5-bin Expected Calibration Error on `[0, 1]` (lower is better) |",
                f"| `p_stay_calm` | `{pers['p_stay_calm']:.4f}` | Diagonal transition probability `P(calm -> calm)` (train fit) |",
                f"| `p_stay_stress` | `{pers['p_stay_stress']:.4f}` | Diagonal transition probability `P(stress -> stress)` (train fit) |",
                f"| `expected_calm_duration_days` | `{pers['expected_calm_duration_days']:.2f}` | Implied mean calm episode length (`1 / (1 - p_00)`) |",
                f"| `expected_stress_duration_days` | `{pers['expected_stress_duration_days']:.2f}` | Implied mean stress episode length (`1 / (1 - p_11)`) |",
                f"| `stationary_stress_share` | `{pers['stationary_stress_share']:.4f}` | Implied long-run stress share from fitted `transmat` |",
                "",
            ]
        )

    lines.extend(
        [
            "## Assumptions",
            "",
        ]
    )
    for item in report["assumptions"]:
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Limitations, Failure Modes & Stress Caveats",
            "",
        ]
    )
    for note in report["limitations"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def export_comparison(
    report: dict[str, Any],
    out_dir: Path | str,
    stem: str = "comparison_report",
) -> tuple[Path, Path]:
    """Export the comparison report as deterministic JSON and Markdown files.

    Args:
        report: Comparison report dictionary produced by :func:`run_comparison`.
        out_dir: Destination directory (created if missing).
        stem: Base filename without extension.

    Returns:
        Tuple of ``(json_path, markdown_path)``.
    """
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / f"{stem}.json"
    md_path = target_dir / f"{stem}.md"

    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    md_path.write_text(render_comparison_markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path
