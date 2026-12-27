"""Deterministic synthetic multi-asset daily price and regime generator.

Produces a reproducible long-format CSV with columns:
``date, asset, close, return, regime``.

Run directly from the repository root:
    python data/generate_sample.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402


def _simulate_regimes(n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Simulate a 2-state Markov chain (0 = calm, 1 = stress) starting in calm."""
    p_calm_to_stress = 0.02
    p_stress_to_calm = 0.10

    regimes = np.zeros(n_days, dtype="int64")
    for t in range(1, n_days):
        draw = rng.random()
        if regimes[t - 1] == 0:
            regimes[t] = 1 if draw < p_calm_to_stress else 0
        else:
            regimes[t] = 0 if draw < p_stress_to_calm else 1
    return regimes


def generate(
    out_path: Path = config.SAMPLE_DATA_PATH,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Generate and persist the deterministic synthetic multi-asset CSV dataset.

    Args:
        out_path: Destination CSV path.
        seed: Fixed integer seed for NumPy's PCG64 generator.

    Returns:
        Generated long-format DataFrame sorted by ``["date", "asset"]``.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=config.START_DATE, end=config.END_DATE)
    n_days = len(dates)
    assets = config.ASSETS
    n_assets = len(assets)

    regimes = _simulate_regimes(n_days=n_days, rng=rng)

    # Per-asset daily drift (mu) and volatility (sigma) aligned with config.ASSETS:
    # (EQ_A, EQ_B, BOND_C, CMDTY_D)
    mu_by_regime: dict[int, np.ndarray] = {
        0: np.array([0.0005, 0.0004, 0.00015, 0.0002], dtype="float64"),
        1: np.array([-0.0020, -0.0018, 0.0003, -0.0008], dtype="float64"),
    }
    sigma_by_regime: dict[int, np.ndarray] = {
        0: np.array([0.010, 0.011, 0.004, 0.009], dtype="float64"),
        1: np.array([0.025, 0.027, 0.008, 0.018], dtype="float64"),
    }
    corr_by_regime: dict[int, np.ndarray] = {
        0: np.array(
            [
                [1.00, 0.55, -0.20, 0.15],
                [0.55, 1.00, -0.15, 0.20],
                [-0.20, -0.15, 1.00, -0.05],
                [0.15, 0.20, -0.05, 1.00],
            ],
            dtype="float64",
        ),
        1: np.array(
            [
                [1.00, 0.85, -0.35, 0.45],
                [0.85, 1.00, -0.30, 0.50],
                [-0.35, -0.30, 1.00, -0.15],
                [0.45, 0.50, -0.15, 1.00],
            ],
            dtype="float64",
        ),
    }
    cholesky_by_regime = {
        state: np.linalg.cholesky(corr) for state, corr in corr_by_regime.items()
    }

    z_shocks = rng.standard_normal(size=(n_days, n_assets))
    returns = np.empty((n_days, n_assets), dtype="float64")
    for t in range(n_days):
        state = int(regimes[t])
        correlated = cholesky_by_regime[state] @ z_shocks[t]
        returns[t] = mu_by_regime[state] + sigma_by_regime[state] * correlated

    closes = 100.0 * np.cumprod(1.0 + returns, axis=0)

    records: list[dict[str, object]] = []
    for t, date in enumerate(dates):
        state = int(regimes[t])
        for j, asset in enumerate(assets):
            records.append(
                {
                    "date": date,
                    "asset": asset,
                    "close": round(float(closes[t, j]), 6),
                    "return": round(float(returns[t, j]), 6),
                    "regime": state,
                }
            )

    df = pd.DataFrame.from_records(records)
    df = df.sort_values(["date", "asset"], kind="mergesort").reset_index(drop=True)

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(
        target,
        index=False,
        date_format="%Y-%m-%d",
        lineterminator="\n",
    )
    return df


if __name__ == "__main__":
    output_df = generate()
    daily_regimes = output_df.groupby("date")["regime"].first()
    stress_share = float(daily_regimes.mean())
    stress_2022 = int(daily_regimes.loc["2022-01-01":"2022-12-31"].sum())
    print(f"Wrote {len(output_df)} rows ({len(daily_regimes)} business days) to {config.SAMPLE_DATA_PATH}")
    print(f"Stress share overall: {stress_share:.2%} | Stress days in 2022: {stress_2022}")
