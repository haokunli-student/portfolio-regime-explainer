"""Deterministic reference baselines for portfolio risk and regime diagnostics.

These are simple, transparent statistical baselines—not an AI/ML model.
- Baseline A: Rolling historical Value-at-Risk (VaR) and Expected Shortfall (ES)
  on an equal-weight portfolio, shifted by 1 business day to prevent look-ahead.
- Baseline B: Rolling volatility threshold classifier with the threshold fitted
  solely on the training split.

TODO (Day 3+): Add a probabilistic AI/ML regime detector (e.g., Gaussian HMM or
Gaussian Mixture Model) and compare it against these baselines on the exact same
embargoed validation and test splits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.data_loader import regime_series, time_split, to_wide_returns


@dataclass(frozen=True)
class BaselineResult:
    """Output bundle from running the deterministic reference baselines."""

    frame: pd.DataFrame
    threshold: float


def equal_weight_returns(wide: pd.DataFrame) -> pd.Series:
    """Compute daily equal-weight portfolio returns across asset columns.

    Args:
        wide: Wide DataFrame of daily asset returns indexed by ``date``.

    Returns:
        Series of daily equal-weight portfolio returns named ``portfolio_return``.
    """
    if wide.empty or wide.shape[1] == 0:
        raise ValueError("Wide returns DataFrame must contain at least one row and column.")
    port = wide.mean(axis=1).astype("float64")
    port.name = "portfolio_return"
    return port


def _window_es(values: np.ndarray, tail_q: float) -> float:
    """Compute historical Expected Shortfall inside a single rolling window."""
    var_cut = float(np.quantile(values, tail_q))
    tail = values[values <= var_cut]
    if tail.size == 0:
        return var_cut
    return float(np.mean(tail))


def rolling_historical_var_es(
    port_ret: pd.Series,
    window: int = config.VAR_WINDOW,
    alpha: float = config.VAR_ALPHA,
) -> pd.DataFrame:
    """Estimate one-step-ahead rolling historical VaR and ES (negative return scale).

    Both series are shifted forward by 1 day so that day ``t`` uses only
    information through day ``t - 1``.

    Args:
        port_ret: Daily portfolio return Series indexed by ``date``.
        window: Rolling lookback window length in business days.
        alpha: Confidence level (e.g. ``0.95`` for the 5% left-tail quantile).

    Returns:
        DataFrame indexed like ``port_ret`` with float columns ``var`` and ``es``.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}.")
    if not (0.5 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly between 0.5 and 1.0, got {alpha}.")

    tail_q = 1.0 - alpha
    var_series = port_ret.rolling(window=window, min_periods=window).quantile(tail_q).shift(1)
    es_series = (
        port_ret.rolling(window=window, min_periods=window)
        .apply(lambda arr: _window_es(arr, tail_q=tail_q), raw=True)
        .shift(1)
    )
    return pd.DataFrame({"var": var_series, "es": es_series}, index=port_ret.index, dtype="float64")


def fit_vol_threshold(
    train_ret: pd.Series,
    vol_window: int = config.REGIME_VOL_WINDOW,
    quantile: float = config.REGIME_VOL_QUANTILE,
) -> float:
    """Fit a stress-regime volatility threshold using the training split only.

    Args:
        train_ret: Daily portfolio returns restricted to the training window.
        vol_window: Rolling standard-deviation window in business days.
        quantile: Quantile in ``(0, 1)`` separating calm and stress regimes.

    Returns:
        Scalar rolling-volatility threshold.
    """
    if vol_window < 2:
        raise ValueError(f"vol_window must be >= 2, got {vol_window}.")
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must lie strictly between 0 and 1, got {quantile}.")

    rolling_vol = train_ret.rolling(window=vol_window, min_periods=vol_window).std(ddof=1).dropna()
    if rolling_vol.empty:
        raise ValueError("Not enough training observations to compute rolling volatility threshold.")
    return float(np.quantile(rolling_vol.to_numpy(dtype="float64"), quantile))


def vol_threshold_regimes(
    port_ret: pd.Series,
    threshold: float,
    vol_window: int = config.REGIME_VOL_WINDOW,
) -> pd.Series:
    """Classify calm (0) vs stress (1) using lagged rolling volatility.

    Day ``t`` compares rolling volatility computed through day ``t - 1`` against
    ``threshold``. Warmup rows remain ``NaN`` until dropped by the caller.

    Args:
        port_ret: Daily portfolio return Series indexed by ``date``.
        threshold: Volatility cutoff fitted on the training period.
        vol_window: Rolling standard-deviation window in business days.

    Returns:
        Float Series indexed like ``port_ret`` containing ``0.0``, ``1.0``, or
        ``NaN`` during warmup.
    """
    lagged_vol = port_ret.rolling(window=vol_window, min_periods=vol_window).std(ddof=1).shift(1)
    pred = pd.Series(np.nan, index=port_ret.index, dtype="float64", name="regime_pred")
    valid = lagged_vol.notna()
    pred.loc[valid] = (lagged_vol.loc[valid] > threshold).astype("float64")
    return pred


def run_baseline(df: pd.DataFrame) -> BaselineResult:
    """Run both deterministic reference baselines on long-format price data.

    Rolling statistics are computed over the full chronological history so that
    validation and test windows have valid lagged warmup values, while the
    volatility threshold is fitted strictly on the training split.

    Args:
        df: Validated long-format price/return DataFrame.

    Returns:
        ``BaselineResult`` containing the aligned output frame (with warmup
        rows removed) and the fitted training-period volatility threshold.
    """
    wide = to_wide_returns(df)
    port_ret = equal_weight_returns(wide)
    true_regime = regime_series(df).reindex(port_ret.index)

    splits = time_split(port_ret)
    threshold = fit_vol_threshold(
        splits.train,
        vol_window=config.REGIME_VOL_WINDOW,
        quantile=config.REGIME_VOL_QUANTILE,
    )

    var_es = rolling_historical_var_es(
        port_ret,
        window=config.VAR_WINDOW,
        alpha=config.VAR_ALPHA,
    )
    regime_pred = vol_threshold_regimes(
        port_ret,
        threshold=threshold,
        vol_window=config.REGIME_VOL_WINDOW,
    )

    combined = pd.DataFrame(
        {
            "portfolio_return": port_ret,
            "var": var_es["var"],
            "es": var_es["es"],
            "regime_true": true_regime.astype("float64"),
            "regime_pred": regime_pred,
        },
        index=port_ret.index,
    ).dropna()

    combined["breach"] = (combined["portfolio_return"] < combined["var"]).astype("int64")
    combined["regime_true"] = combined["regime_true"].astype("int64")
    combined["regime_pred"] = combined["regime_pred"].astype("int64")
    combined = combined[
        ["portfolio_return", "var", "es", "breach", "regime_true", "regime_pred"]
    ]
    combined.index.name = "date"
    return BaselineResult(frame=combined, threshold=threshold)
