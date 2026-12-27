"""Smoke tests for data loading, time splitting, baseline execution, metrics, and UI."""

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

from app.main import cli, run_pipeline  # noqa: E402
from data.generate_sample import generate  # noqa: E402
from src import config  # noqa: E402
from src.baseline import run_baseline  # noqa: E402
from src.data_loader import check_missing, load_prices, time_split  # noqa: E402


def test_load_prices_and_missing_checks() -> None:
    """Bundled sample dataset loads cleanly with expected columns, assets, and dates."""
    df = load_prices()
    assert list(df.columns) == list(config.REQUIRED_COLUMNS.keys())
    assert set(df["asset"].unique()) == set(config.ASSETS)
    assert df["date"].nunique() >= 1000
    assert all(count == 0 for count in check_missing(df).values())


def test_time_split_chronological_and_embargo() -> None:
    """Time splits are non-empty, non-overlapping, and apply the leading embargo."""
    df = load_prices()
    splits = time_split(df)

    assert not splits.train.empty
    assert not splits.val.empty
    assert not splits.test.empty

    train_max = splits.train["date"].max()
    val_min = splits.val["date"].min()
    val_max = splits.val["date"].max()
    test_min = splits.test["date"].min()

    assert train_max < val_min
    assert val_max < test_min

    # Gap between last train date and first val date must exceed 5 business days.
    all_bdays = pd.DatetimeIndex(sorted(df["date"].unique()))
    gap_train_val = int(((all_bdays > train_max) & (all_bdays < val_min)).sum())
    assert gap_train_val >= config.EMBARGO_DAYS
    assert (val_min - train_max).days > config.EMBARGO_DAYS


def test_baseline_output_shape_and_finiteness() -> None:
    """Baseline produces expected columns with no NaN or Inf values."""
    df = load_prices()
    result = run_baseline(df)
    frame = result.frame

    expected_cols = [
        "portfolio_return",
        "var",
        "es",
        "breach",
        "regime_true",
        "regime_pred",
    ]
    assert list(frame.columns) == expected_cols
    assert len(frame) > 0

    numeric_values = frame.to_numpy(dtype="float64")
    assert np.all(np.isfinite(numeric_values))
    assert math.isfinite(result.threshold) and result.threshold > 0.0


def test_pipeline_metrics_and_test_period() -> None:
    """Test-split evaluation returns finite metrics within the 2022 window."""
    eval_frame, report = run_pipeline(split="test")
    assert not eval_frame.empty
    assert report["period"]["start"].startswith("2022-")
    assert report["period"]["end"].startswith("2022-")

    metrics = report["metrics"]
    for name, value in metrics.items():
        assert math.isfinite(value), f"Metric {name} is not finite: {value}"
    assert 0.0 <= metrics["kupiec_p_value"] <= 1.0


def test_cli_exports_reports_with_disclaimer(tmp_path: Path) -> None:
    """Headless CLI exits cleanly and writes valid JSON and Markdown reports."""
    rc = cli(["--cli", "--split", "test", "--out", str(tmp_path)])
    assert rc == 0

    json_path = tmp_path / "baseline_report.json"
    md_path = tmp_path / "baseline_report.md"
    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert "metrics" in parsed
    assert parsed["disclaimer"] == config.DISCLAIMER_SHORT

    md_text = md_path.read_text(encoding="utf-8")
    assert config.DISCLAIMER_SHORT in md_text


def test_generator_is_byte_deterministic(tmp_path: Path) -> None:
    """Regenerating the sample CSV with default seed produces byte-identical output."""
    regen_path = tmp_path / "regen.csv"
    generate(out_path=regen_path, seed=config.SEED)
    assert regen_path.read_bytes() == config.SAMPLE_DATA_PATH.read_bytes()


def test_streamlit_app_renders_without_exception() -> None:
    """Streamlit entrypoint renders cleanly under AppTest with no exceptions."""
    from streamlit.testing.v1 import AppTest

    app_file = PROJECT_ROOT / "app" / "main.py"
    at = AppTest.from_file(str(app_file), default_timeout=60).run()
    assert not at.exception
