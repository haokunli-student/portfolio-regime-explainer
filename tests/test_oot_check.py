"""Offline unit tests for the optional real-data OOT check helper."""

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
from src.eval.oot_check import main as oot_main  # noqa: E402
from src.eval.oot_check import parse_public_series  # noqa: E402


def test_parse_public_series_stooq_and_fred() -> None:
    """Parses both Stooq and FRED schemas, dropping non-numeric '.' placeholders."""
    stooq_df = pd.DataFrame(
        {
            "Date": ["2024-01-03", "2024-01-02", "2024-01-04"],
            "Open": [100.0, 99.0, 101.0],
            "Close": [101.0, 100.0, 103.02],
        }
    )
    stooq_ret = parse_public_series(stooq_df)
    assert len(stooq_ret) == 2
    assert stooq_ret.index.is_monotonic_increasing
    assert math.isclose(float(stooq_ret.iloc[0]), 0.01, abs_tol=1e-12)

    fred_df = pd.DataFrame(
        {
            "DATE": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
            "SP500": ["4700.0", ".", "4747.0", "4794.47"],
        }
    )
    fred_ret = parse_public_series(fred_df)
    assert len(fred_ret) == 2
    assert math.isclose(float(fred_ret.iloc[0]), 0.01, abs_tol=1e-12)


def test_oot_cli_local_csv_exports_finite_reports(tmp_path: Path) -> None:
    """Local CSV OOT CLI run exits 0 and exports finite JSON and Markdown reports."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=300)
    rets = rng.normal(loc=0.0002, scale=0.012, size=len(dates))
    closes = 100.0 * np.cumprod(1.0 + rets)

    csv_path = tmp_path / "sample_index.csv"
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": closes}).to_csv(
        csv_path, index=False
    )

    out_dir = tmp_path / "reports"
    rc = oot_main(["--csv", str(csv_path), "--out", str(out_dir)])
    assert rc == 0

    json_path = out_dir / "oot_report.json"
    md_path = out_dir / "oot_report.md"
    assert json_path.exists()
    assert md_path.exists()

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["status"] == "completed"
    assert parsed["disclaimer"] == config.DISCLAIMER_SHORT
    for model_key in ("baseline", "hmm"):
        for metric_name, val in parsed["models"][model_key].items():
            assert math.isfinite(float(val)), f"{model_key}.{metric_name} not finite: {val}"

    md_text = md_path.read_text(encoding="utf-8")
    assert config.DISCLAIMER_SHORT in md_text
    assert "OOT Metrics Comparison" in md_text


def test_oot_cli_url_invalid_skips_cleanly_offline(tmp_path: Path) -> None:
    """Invalid/non-network --url degrades cleanly to skipped_offline with exit code 0."""
    out_dir = tmp_path / "url_skip"
    rc = oot_main(["--url", "ftp://invalid.local/series.csv", "--out", str(out_dir)])
    assert rc == 0

    parsed = json.loads((out_dir / "oot_report.json").read_text(encoding="utf-8"))
    assert parsed["status"] == "skipped_offline"
    assert parsed["source"]["url"] == "ftp://invalid.local/series.csv"
    assert parsed["disclaimer"] == config.DISCLAIMER_SHORT
    assert "Reason skipped:" in (out_dir / "oot_report.md").read_text(encoding="utf-8")
