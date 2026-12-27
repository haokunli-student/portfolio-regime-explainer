"""Data loading, schema validation, missing-value checks, and chronological splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd

from src import config

_SplitObjT = TypeVar("_SplitObjT", pd.DataFrame, pd.Series)


class DataValidationError(ValueError):
    """Raised when input market data violates schema or quality constraints."""


@dataclass(frozen=True)
class TimeSplit:
    """Chronological train, validation, and test subsets with optional embargo."""

    train: pd.DataFrame | pd.Series
    val: pd.DataFrame | pd.Series
    test: pd.DataFrame | pd.Series


def check_missing(df: pd.DataFrame) -> dict[str, int]:
    """Count missing values in each required column present in ``df``.

    Args:
        df: Input DataFrame to inspect.

    Returns:
        Mapping from required column name to integer missing-value count.
    """
    return {
        col: int(df[col].isna().sum())
        for col in config.REQUIRED_COLUMNS
        if col in df.columns
    }


def validate_schema(df: pd.DataFrame) -> None:
    """Validate required columns, dtypes, domain constraints, and uniqueness.

    Args:
        df: Input DataFrame expected to follow ``config.REQUIRED_COLUMNS``.

    Raises:
        DataValidationError: If any schema or domain check fails.
    """
    missing_cols = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise DataValidationError("Input DataFrame is empty.")

    try:
        dates = pd.to_datetime(df["date"], errors="raise")
        assets = df["asset"].astype("object")
        closes = pd.to_numeric(df["close"], errors="raise").astype("float64")
        returns = pd.to_numeric(df["return"], errors="raise").astype("float64")
        regimes_raw = pd.to_numeric(df["regime"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Failed to coerce column dtypes: {exc}") from exc

    if not regimes_raw.isna().any():
        if not np.all(np.equal(regimes_raw.to_numpy(), np.floor(regimes_raw.to_numpy()))):
            raise DataValidationError("Column 'regime' must contain integer values 0 or 1.")
        regimes = regimes_raw.astype("int64")
        invalid_regimes = sorted(set(regimes.unique()) - {0, 1})
        if invalid_regimes:
            raise DataValidationError(
                f"Column 'regime' must contain only {{0, 1}}, found: {invalid_regimes}"
            )

    if dates.isna().any():
        # Missing check handles reporting when strict=True; still validate non-null rows.
        pass

    non_null_closes = closes.dropna()
    if not (non_null_closes > 0).all():
        raise DataValidationError("Column 'close' must be strictly positive (> 0).")

    non_null_returns = returns.dropna().to_numpy(dtype="float64")
    if not np.all(np.isfinite(non_null_returns)):
        raise DataValidationError("Column 'return' contains non-finite values (Inf/-Inf).")

    non_null_assets = set(assets.dropna().astype(str).unique())
    unexpected_assets = sorted(non_null_assets - set(config.ASSETS))
    if unexpected_assets:
        raise DataValidationError(
            f"Unexpected asset identifiers: {unexpected_assets}. "
            f"Allowed assets: {list(config.ASSETS)}"
        )

    dup_mask = df.duplicated(subset=["date", "asset"], keep=False)
    if dup_mask.any():
        n_dups = int(dup_mask.sum())
        raise DataValidationError(f"Found {n_dups} duplicate (date, asset) rows.")


def load_prices(path: Path | None = None, strict: bool = True) -> pd.DataFrame:
    """Load and validate the long-format multi-asset price/return dataset.

    Args:
        path: Optional path to a CSV file. Defaults to ``config.SAMPLE_DATA_PATH``.
        strict: If ``True``, raise ``DataValidationError`` on any missing values.

    Returns:
        Validated DataFrame sorted by ``["date", "asset"]``.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        DataValidationError: If schema validation or strict missing checks fail.
    """
    csv_path = Path(path) if path is not None else config.SAMPLE_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path, parse_dates=["date"])
    validate_schema(df)

    missing_counts = check_missing(df)
    if strict and any(count > 0 for count in missing_counts.values()):
        raise DataValidationError(f"Missing values detected: {missing_counts}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["asset"] = df["asset"].astype("object")
    df["close"] = df["close"].astype("float64")
    df["return"] = df["return"].astype("float64")
    df["regime"] = df["regime"].astype("int64")
    df = df.sort_values(["date", "asset"], kind="mergesort").reset_index(drop=True)
    return df


def to_wide_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot long-format returns to a sorted ``date x asset`` DataFrame.

    Args:
        df: Validated long-format price/return DataFrame.

    Returns:
        Wide DataFrame indexed by ``date`` with one column per asset.
    """
    wide = df.pivot(index="date", columns="asset", values="return").sort_index()
    ordered_cols = [asset for asset in config.ASSETS if asset in wide.columns]
    extra_cols = [col for col in wide.columns if col not in ordered_cols]
    return wide[ordered_cols + extra_cols].astype("float64")


def regime_series(df: pd.DataFrame) -> pd.Series:
    """Extract a single daily latent regime series from long-format data.

    Args:
        df: Validated long-format price/return DataFrame.

    Returns:
        Integer Series indexed by ``date`` with values in ``{0, 1}``.

    Raises:
        DataValidationError: If multiple distinct regime values exist on the same date.
    """
    per_date_nunique = df.groupby("date")["regime"].nunique()
    inconsistent_dates = per_date_nunique[per_date_nunique > 1]
    if not inconsistent_dates.empty:
        sample_date = inconsistent_dates.index[0]
        raise DataValidationError(
            f"Inconsistent regime labels on date {sample_date.strftime('%Y-%m-%d')}."
        )
    series = df.groupby("date")["regime"].first().sort_index().astype("int64")
    series.name = "regime"
    return series


def _extract_dates(obj: pd.DataFrame | pd.Series, date_col: str) -> pd.DatetimeIndex:
    """Return a DatetimeIndex corresponding to each row/entry in ``obj``."""
    if isinstance(obj, pd.DataFrame) and date_col in obj.columns:
        return pd.DatetimeIndex(pd.to_datetime(obj[date_col]))
    if isinstance(obj.index, pd.DatetimeIndex):
        return obj.index
    raise DataValidationError(
        f"Object must have a DatetimeIndex or a '{date_col}' column for time splitting."
    )


def _apply_embargo(
    subset: _SplitObjT,
    dates: pd.DatetimeIndex,
    embargo_days: int,
) -> _SplitObjT:
    """Drop the first ``embargo_days`` unique dates from a split subset."""
    if embargo_days <= 0 or len(subset) == 0:
        return subset
    unique_dates = pd.DatetimeIndex(sorted(dates.unique()))
    if embargo_days >= len(unique_dates):
        return subset.iloc[0:0]
    cutoff_date = unique_dates[embargo_days]
    return subset.loc[dates >= cutoff_date]


def time_split(
    obj: pd.DataFrame | pd.Series,
    *,
    train: tuple[str, str] = (config.TRAIN_START, config.TRAIN_END),
    val: tuple[str, str] = (config.VAL_START, config.VAL_END),
    test: tuple[str, str] = (config.TEST_START, config.TEST_END),
    embargo_days: int = config.EMBARGO_DAYS,
    date_col: str = "date",
) -> TimeSplit:
    """Split a time-indexed object into chronological train/val/test windows.

    The first ``embargo_days`` unique dates are dropped from both the validation
    and test windows to reduce rolling-window leakage across boundaries.

    Args:
        obj: DataFrame or Series with either a ``date_col`` column or a
            ``DatetimeIndex``.
        train: Inclusive ``(start, end)`` ISO date tuple for training.
        val: Inclusive ``(start, end)`` ISO date tuple for validation.
        test: Inclusive ``(start, end)`` ISO date tuple for testing.
        embargo_days: Number of leading unique dates to drop from ``val`` and
            ``test``. Must be non-negative.
        date_col: Name of the date column when ``obj`` is a DataFrame without
            relying on its index.

    Returns:
        ``TimeSplit`` containing the filtered ``train``, ``val``, and ``test``
        objects in chronological order.

    Raises:
        ValueError: If ``embargo_days < 0`` or split boundaries overlap or are
            out of chronological order.
    """
    if embargo_days < 0:
        raise ValueError(f"embargo_days must be non-negative, got {embargo_days}.")

    train_s, train_e = pd.Timestamp(train[0]), pd.Timestamp(train[1])
    val_s, val_e = pd.Timestamp(val[0]), pd.Timestamp(val[1])
    test_s, test_e = pd.Timestamp(test[0]), pd.Timestamp(test[1])

    if not (train_s <= train_e < val_s <= val_e < test_s <= test_e):
        raise ValueError(
            "Split date windows must be strictly chronological and non-overlapping: "
            f"train={train}, val={val}, test={test}."
        )

    dates = _extract_dates(obj, date_col=date_col)

    train_mask = (dates >= train_s) & (dates <= train_e)
    val_mask = (dates >= val_s) & (dates <= val_e)
    test_mask = (dates >= test_s) & (dates <= test_e)

    train_part = obj.loc[train_mask].copy()
    val_raw = obj.loc[val_mask].copy()
    test_raw = obj.loc[test_mask].copy()

    val_part = _apply_embargo(val_raw, dates[val_mask], embargo_days)
    test_part = _apply_embargo(test_raw, dates[test_mask], embargo_days)

    for label, part in (("train", train_part), ("val", val_part), ("test", test_part)):
        if len(part) > 0:
            part_dates = _extract_dates(part, date_col=date_col)
            assert part_dates.is_monotonic_increasing, (
                f"Split '{label}' is not monotonically sorted by date."
            )

    if len(train_part) > 0 and len(val_part) > 0:
        assert _extract_dates(train_part, date_col).max() < _extract_dates(val_part, date_col).min()
    if len(val_part) > 0 and len(test_part) > 0:
        assert _extract_dates(val_part, date_col).max() < _extract_dates(test_part, date_col).min()

    return TimeSplit(train=train_part, val=val_part, test=test_part)
