"""Evaluation metrics and JSON/Markdown report exporters.

Metrics focus on risk-forecast calibration and regime-classification quality
rather than return optimization, keeping the evaluation aligned with the
educational, non-advisory scope of the project.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config


def var_breach_rate(returns: pd.Series | np.ndarray, var: pd.Series | np.ndarray) -> float:
    """Compute the empirical fraction of days where returns fall below VaR.

    Args:
        returns: Realized daily portfolio returns.
        var: One-step-ahead VaR forecasts on the same return scale (negative).

    Returns:
        Fraction of observations with ``return < var``.
    """
    r = np.asarray(returns, dtype="float64")
    v = np.asarray(var, dtype="float64")
    if r.size == 0 or r.shape != v.shape:
        raise ValueError("returns and var must be non-empty arrays of identical shape.")
    return float(np.mean(r < v))


def kupiec_pof(breaches: int, n: int, alpha: float = config.VAR_ALPHA) -> dict[str, float]:
    """Compute Kupiec's Proportion-of-Failures (POF) likelihood-ratio test.

    Uses the exact chi-square(1) survival function ``math.erfc(sqrt(lr / 2))``
    so no external ``scipy`` dependency is required.

    Args:
        breaches: Observed count of VaR exceedances (``return < var``).
        n: Total number of evaluated observations.
        alpha: VaR confidence level (default ``0.95``).

    Returns:
        Dictionary with keys ``lr`` and ``p_value``.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}.")
    if not (0 <= breaches <= n):
        raise ValueError(f"breaches must satisfy 0 <= breaches <= n, got {breaches} / {n}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}.")

    p = 1.0 - alpha
    p_hat = breaches / n

    # Log-likelihood under null H0: true breach rate equals p
    log_l0 = breaches * math.log(p) + (n - breaches) * math.log(1.0 - p)

    # Log-likelihood under alternative H1: MLE p_hat (0 * log(0) := 0)
    log_l1 = 0.0
    if breaches > 0:
        log_l1 += breaches * math.log(p_hat)
    if breaches < n:
        log_l1 += (n - breaches) * math.log(1.0 - p_hat)

    lr = max(0.0, -2.0 * (log_l0 - log_l1))
    p_value = math.erfc(math.sqrt(lr / 2.0))
    return {"lr": float(lr), "p_value": float(p_value)}


def pinball_loss(
    returns: pd.Series | np.ndarray,
    quantile_forecast: pd.Series | np.ndarray,
    q: float = 0.05,
) -> float:
    """Compute mean quantile (pinball) loss for a left-tail forecast.

    Args:
        returns: Realized daily portfolio returns.
        quantile_forecast: Forecasted ``q``-quantile values.
        q: Target quantile level in ``(0, 1)``.

    Returns:
        Mean pinball loss (lower indicates better quantile calibration).
    """
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must lie strictly between 0 and 1, got {q}.")
    r = np.asarray(returns, dtype="float64")
    qf = np.asarray(quantile_forecast, dtype="float64")
    if r.size == 0 or r.shape != qf.shape:
        raise ValueError("returns and quantile_forecast must be non-empty and identically shaped.")
    diff = r - qf
    loss = np.where(diff >= 0.0, q * diff, (q - 1.0) * diff)
    return float(np.mean(loss))


def balanced_accuracy(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Compute binary balanced accuracy (mean of class-wise recalls).

    If only one class is present in ``y_true``, returns recall for the present
    class so the metric remains well-defined and finite.

    Args:
        y_true: Ground-truth binary labels in ``{0, 1}``.
        y_pred: Predicted binary labels in ``{0, 1}``.

    Returns:
        Balanced accuracy in ``[0.0, 1.0]``.
    """
    yt = np.asarray(y_true, dtype="int64")
    yp = np.asarray(y_pred, dtype="int64")
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")

    recalls: list[float] = []
    for cls in (0, 1):
        mask = yt == cls
        if np.any(mask):
            recalls.append(float(np.mean(yp[mask] == cls)))
    return float(np.mean(recalls))


def f1_score(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    positive: int = 1,
) -> float:
    """Compute binary F1 score for ``positive`` class with safe zero division.

    Args:
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        positive: Positive class label (default ``1`` for stress regime).

    Returns:
        F1 score in ``[0.0, 1.0]``, or ``0.0`` when precision+recall is zero.
    """
    yt = np.asarray(y_true, dtype="int64")
    yp = np.asarray(y_pred, dtype="int64")
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")

    tp = int(np.sum((yt == positive) & (yp == positive)))
    fp = int(np.sum((yt != positive) & (yp == positive)))
    fn = int(np.sum((yt == positive) & (yp != positive)))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 0.0
    return float((2 * tp) / denom)


def max_drawdown(returns: pd.Series | np.ndarray) -> float:
    """Compute descriptive maximum peak-to-trough drawdown (<= 0.0).

    Provided strictly as a descriptive risk statistic for the evaluated window,
    not as a return claim or forward-looking guarantee.

    Args:
        returns: Sequence of simple daily returns.

    Returns:
        Most negative drawdown value (``<= 0.0``).
    """
    r = np.asarray(returns, dtype="float64")
    if r.size == 0:
        raise ValueError("returns must be non-empty.")
    wealth = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    drawdowns = wealth / peaks - 1.0
    return float(min(0.0, float(np.min(drawdowns))))


def evaluate(frame: pd.DataFrame, alpha: float = config.VAR_ALPHA) -> dict[str, float]:
    """Evaluate baseline VaR calibration and regime diagnostics on a frame.

    Args:
        frame: Baseline output frame containing ``portfolio_return``, ``var``,
            ``breach``, ``regime_true``, and ``regime_pred``.
        alpha: VaR confidence level (default ``0.95``).

    Returns:
        Dictionary of finite scalar evaluation metrics.
    """
    required = {"portfolio_return", "var", "breach", "regime_true", "regime_pred"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Evaluation frame missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Evaluation frame is empty.")

    n_obs = int(len(frame))
    breaches = int(np.sum(frame["portfolio_return"].to_numpy() < frame["var"].to_numpy()))
    pof = kupiec_pof(breaches=breaches, n=n_obs, alpha=alpha)
    tail_q = 1.0 - alpha

    return {
        "n_obs": float(n_obs),
        "var_breach_rate": var_breach_rate(frame["portfolio_return"], frame["var"]),
        "expected_breach_rate": float(tail_q),
        "kupiec_lr": pof["lr"],
        "kupiec_p_value": pof["p_value"],
        "pinball_loss_q05": pinball_loss(frame["portfolio_return"], frame["var"], q=tail_q),
        "regime_balanced_accuracy": balanced_accuracy(frame["regime_true"], frame["regime_pred"]),
        "regime_f1_stress": f1_score(frame["regime_true"], frame["regime_pred"], positive=1),
        "max_drawdown_descriptive": max_drawdown(frame["portfolio_return"]),
    }


def build_report(
    metrics: dict[str, float],
    *,
    split_name: str,
    start: str,
    end: str,
    threshold: float,
) -> dict[str, Any]:
    """Assemble a structured evaluation report dictionary with assumptions.

    Args:
        metrics: Scalar evaluation metrics from :func:`evaluate`.
        split_name: Split label (e.g., ``"val"`` or ``"test"``).
        start: First evaluated date in ISO format (``YYYY-MM-DD``).
        end: Last evaluated date in ISO format (``YYYY-MM-DD``).
        threshold: Training-period rolling volatility threshold used by the
            regime baseline.

    Returns:
        JSON-serializable report dictionary.
    """
    return {
        "project": "Portfolio Regime Explainer",
        "baseline_description": (
            f"Equal-weight portfolio; rolling {config.VAR_WINDOW}-day historical "
            f"VaR/ES at {int(config.VAR_ALPHA * 100)}% confidence (1-day lag); "
            f"rolling {config.REGIME_VOL_WINDOW}-day volatility threshold classifier "
            f"(threshold={threshold:.6f}, fitted on train split at "
            f"{int(config.REGIME_VOL_QUANTILE * 100)}th percentile)."
        ),
        "split": split_name,
        "period": {"start": start, "end": end},
        "embargo_days": config.EMBARGO_DAYS,
        "seed": config.SEED,
        "vol_threshold_train": float(threshold),
        "assumptions": [
            "Synthetic, seeded multi-asset daily returns (not real market data).",
            "Equal-weight portfolio rebalanced daily with no drift.",
            f"Rolling {config.VAR_WINDOW}-day historical VaR/ES window shifted by 1 day.",
            "No transaction costs, taxes, slippage, dividends, or liquidity constraints.",
            "Conditionally Gaussian regime shocks understate real-world fat tails.",
        ],
        "metrics": {k: float(v) for k, v in metrics.items()},
        "disclaimer": config.DISCLAIMER_SHORT,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    """Format a report dictionary as clean, readable Markdown."""
    metrics: dict[str, float] = report["metrics"]
    lines = [
        "# Baseline Evaluation Report",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
        "",
        f"- **Split:** `{report['split']}`",
        f"- **Evaluated period:** `{report['period']['start']}` to `{report['period']['end']}`",
        f"- **Embargo days:** `{report['embargo_days']}`",
        f"- **Seed:** `{report['seed']}`",
        f"- **Baseline:** {report['baseline_description']}",
        "",
        "## Metrics",
        "",
        "| Metric | Value | Notes |",
        "| :--- | ---: | :--- |",
        f"| `n_obs` | `{int(metrics['n_obs'])}` | Evaluated business days |",
        f"| `var_breach_rate` | `{metrics['var_breach_rate']:.4f}` | Observed fraction `return < VaR` |",
        f"| `expected_breach_rate` | `{metrics['expected_breach_rate']:.4f}` | Nominal tail probability `1 - alpha` |",
        f"| `kupiec_lr` | `{metrics['kupiec_lr']:.4f}` | Kupiec POF likelihood ratio |",
        f"| `kupiec_p_value` | `{metrics['kupiec_p_value']:.4f}` | Two-sided chi-square(1) p-value |",
        f"| `pinball_loss_q05` | `{metrics['pinball_loss_q05']:.6f}` | Left-tail quantile loss (lower is better) |",
        f"| `regime_balanced_accuracy` | `{metrics['regime_balanced_accuracy']:.4f}` | Mean recall across calm/stress |",
        f"| `regime_f1_stress` | `{metrics['regime_f1_stress']:.4f}` | F1 score on stress class (`1`) |",
        f"| `max_drawdown_descriptive` | `{metrics['max_drawdown_descriptive']:.4f}` | Descriptive peak-to-trough drawdown |",
        "",
        "## Assumptions",
        "",
    ]
    for item in report["assumptions"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def export_report(
    report: dict[str, Any],
    out_dir: Path | str,
    stem: str = "baseline_report",
) -> tuple[Path, Path]:
    """Export a report dictionary as deterministic JSON and Markdown files.

    Args:
        report: Structured report dictionary from :func:`build_report`.
        out_dir: Target output directory (created if missing).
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
    md_path.write_text(_render_markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path


def regime_switch_diagnostics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
) -> dict[str, float | None]:
    """Compute regime-switching turnover and stress-onset detection lag metrics.

    Diagnostics measure how often a detector changes state (turnover) and how
    many business days elapse after a true calm-to-stress transition (``0 -> 1``)
    before the detector flags stress within the same true stress episode.

    Args:
        y_true: Ground-truth binary regime labels in ``{0, 1}``.
        y_pred: Predicted binary regime labels in ``{0, 1}``.

    Returns:
        Dictionary containing:
        - ``true_switches``: Count of label changes in ``y_true``.
        - ``pred_switches``: Count of label changes in ``y_pred``.
        - ``switch_rate_pred``: ``pred_switches / (n - 1)`` (``0.0`` if ``n <= 1``).
        - ``stress_onsets``: Count of ``0 -> 1`` transitions in ``y_true`` (first
          row never counts as an onset).
        - ``onsets_detected``: Number of onsets where ``y_pred == 1`` occurs at
          least once during that true stress episode.
        - ``mean_detection_lag_days``: Mean ``(first_pred_idx - onset_idx)``
          across detected onsets, or ``None`` if no onset was detected.
    """
    yt = np.asarray(y_true, dtype="int64")
    yp = np.asarray(y_pred, dtype="int64")
    if yt.size == 0 or yt.shape != yp.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")

    n = int(yt.size)
    true_switches = int(np.sum(yt[1:] != yt[:-1])) if n > 1 else 0
    pred_switches = int(np.sum(yp[1:] != yp[:-1])) if n > 1 else 0
    switch_rate_pred = float(pred_switches / (n - 1)) if n > 1 else 0.0

    onset_indices = [idx for idx in range(1, n) if yt[idx - 1] == 0 and yt[idx] == 1]
    lags: list[int] = []
    for onset in onset_indices:
        end = onset
        while end < n and yt[end] == 1:
            end += 1
        episode_preds = yp[onset:end]
        hits = np.flatnonzero(episode_preds == 1)
        if hits.size > 0:
            lags.append(int(hits[0]))

    mean_lag: float | None = float(np.mean(lags)) if lags else None
    return {
        "true_switches": float(true_switches),
        "pred_switches": float(pred_switches),
        "switch_rate_pred": switch_rate_pred,
        "stress_onsets": float(len(onset_indices)),
        "onsets_detected": float(len(lags)),
        "mean_detection_lag_days": mean_lag,
    }


def brier_score(
    y_true: pd.Series | np.ndarray,
    p: pd.Series | np.ndarray,
) -> float:
    """Compute the binary Brier score (mean squared probability error).

    Used strictly as a probability-calibration diagnostic (lower is better).

    Args:
        y_true: Ground-truth binary labels in ``{0, 1}``.
        p: Predicted probabilities for class ``1`` in ``[0.0, 1.0]``.

    Returns:
        Scalar mean squared error in ``[0.0, 1.0]``.
    """
    yt = np.asarray(y_true, dtype="float64")
    probs = np.asarray(p, dtype="float64")
    if yt.size == 0 or yt.shape != probs.shape:
        raise ValueError("y_true and p must be non-empty arrays of identical shape.")
    return float(np.mean((probs - yt) ** 2))


def expected_calibration_error(
    y_true: pd.Series | np.ndarray,
    p: pd.Series | np.ndarray,
    n_bins: int = 5,
) -> float:
    """Compute uniform-bin Expected Calibration Error (ECE) on ``[0, 1]``.

    Uses ``n_bins`` equal-width bins spanning ``[0.0, 1.0]`` with the final bin
    right-inclusive. Lower values indicate better probability calibration.

    Args:
        y_true: Ground-truth binary labels in ``{0, 1}``.
        p: Predicted probabilities for class ``1`` in ``[0.0, 1.0]``.
        n_bins: Number of uniform-width probability bins (default ``5``).

    Returns:
        Weighted mean absolute calibration gap in ``[0.0, 1.0]``.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    yt = np.asarray(y_true, dtype="float64")
    probs = np.asarray(p, dtype="float64")
    if yt.size == 0 or yt.shape != probs.shape:
        raise ValueError("y_true and p must be non-empty arrays of identical shape.")
    if not np.all(np.isfinite(probs)) or not np.all((probs >= 0.0) & (probs <= 1.0)):
        raise ValueError("Predicted probabilities must be finite and within [0.0, 1.0].")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = float(yt.size)
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n_total) * abs(float(np.mean(yt[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def transition_persistence_summary(transmat: np.ndarray) -> dict[str, float]:
    """Summarize 2-state Markov transition persistence and implied regime durations.

    Args:
        transmat: Row-stochastic ``2 x 2`` transition matrix ``A`` where state
            ``0`` is calm and state ``1`` is stress.

    Returns:
        Dictionary with ``p_stay_calm``, ``p_stay_stress``,
        ``expected_calm_duration_days``, ``expected_stress_duration_days``,
        and ``stationary_stress_share``.
    """
    mat = np.asarray(transmat, dtype="float64")
    if mat.shape != (2, 2):
        raise ValueError(f"Expected a (2, 2) transition matrix, got shape {mat.shape}.")
    if not np.all(np.isfinite(mat)):
        raise ValueError("Transition matrix contains non-finite values.")

    p00 = float(mat[0, 0])
    p01 = float(mat[0, 1])
    p10 = float(mat[1, 0])
    p11 = float(mat[1, 1])
    return {
        "p_stay_calm": p00,
        "p_stay_stress": p11,
        "expected_calm_duration_days": float(1.0 / max(1.0 - p00, 1e-12)),
        "expected_stress_duration_days": float(1.0 / max(1.0 - p11, 1e-12)),
        "stationary_stress_share": float(p01 / max(p01 + p10, 1e-12)),
    }
