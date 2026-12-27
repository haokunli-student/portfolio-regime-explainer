"""Centralized configuration, paths, constants, and educational disclaimer.

All settings use deterministic defaults and can be overridden optionally via
process environment variables (``PRE_DATA_PATH``, ``PRE_REPORT_DIR``, and
``PRE_SEED``). No external API keys or paid services are required.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

SEED: int = int(os.environ.get("PRE_SEED", "42"))

DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLE_DATA_PATH: Path = Path(
    os.environ.get("PRE_DATA_PATH", str(DATA_DIR / "sample" / "synthetic_prices.csv"))
)
REPORT_DIR: Path = Path(os.environ.get("PRE_REPORT_DIR", str(PROJECT_ROOT / "reports")))

ASSETS: tuple[str, ...] = ("EQ_A", "EQ_B", "BOND_C", "CMDTY_D")
START_DATE: str = "2019-01-01"
END_DATE: str = "2022-12-30"

TRAIN_START: str = "2019-01-01"
TRAIN_END: str = "2020-12-31"
VAL_START: str = "2021-01-01"
VAL_END: str = "2021-12-31"
TEST_START: str = "2022-01-01"
TEST_END: str = "2022-12-31"
EMBARGO_DAYS: int = 5

VAR_ALPHA: float = 0.95
VAR_WINDOW: int = 60
REGIME_VOL_WINDOW: int = 20
REGIME_VOL_QUANTILE: float = 0.80

HMM_N_STATES: int = 2
HMM_N_INIT: int = 3
HMM_MAX_ITER: int = 100
HMM_TOL: float = 1e-4
HMM_REG_COVAR: float = 1e-6
HMM_STRESS_PROB_THRESHOLD: float = 0.5

REQUIRED_COLUMNS: dict[str, str] = {
    "date": "datetime64[ns]",
    "asset": "object",
    "close": "float64",
    "return": "float64",
    "regime": "int64",
}

DISCLAIMER_SHORT: str = (
    "Educational prototype only: this tool uses synthetic data to illustrate "
    "portfolio risk-estimation baselines and market-regime diagnostics. It does "
    "not provide personalized investment advice, makes no buy/sell/hold "
    "recommendations, and promises no returns. Simulated or past behavior is not "
    "indicative of future results."
)
