"""Minimal runnable entrypoint supporting both Streamlit UI and headless CLI mode.

Usage:
    streamlit run app/main.py
    python -m app.main --cli --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.baseline import run_baseline  # noqa: E402
from src.data_loader import load_prices, time_split  # noqa: E402
from src.eval.metrics import _render_markdown, build_report, evaluate, export_report  # noqa: E402

SplitName = Literal["val", "test"]


def run_pipeline(split: SplitName = "test") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the deterministic baseline pipeline and evaluate an embargoed split.

    Args:
        split: Target evaluation window (``"val"`` or ``"test"``).

    Returns:
        Tuple of ``(evaluated_frame, report_dict)``.
    """
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}.")

    prices = load_prices()
    baseline = run_baseline(prices)
    splits = time_split(baseline.frame)
    eval_frame = splits.val if split == "val" else splits.test

    assert isinstance(eval_frame, pd.DataFrame)
    if eval_frame.empty:
        raise ValueError(f"Evaluated split '{split}' is empty after warmup and embargo.")

    metrics = evaluate(eval_frame, alpha=config.VAR_ALPHA)
    start_str = eval_frame.index.min().strftime("%Y-%m-%d")
    end_str = eval_frame.index.max().strftime("%Y-%m-%d")
    report = build_report(
        metrics,
        split_name=split,
        start=start_str,
        end=end_str,
        threshold=baseline.threshold,
    )
    return eval_frame, report


def cli(argv: list[str] | None = None) -> int:
    """Execute the pipeline headlessly and export JSON/Markdown reports.

    Args:
        argv: Optional list of CLI arguments. Defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (``0`` on success).
    """
    parser = argparse.ArgumentParser(
        description="Portfolio Regime Explainer (educational baseline CLI)."
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Run the pipeline in headless CLI mode and export reports.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
        help="Evaluation split to report (default: test).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.REPORT_DIR,
        help="Output directory for JSON and Markdown reports.",
    )
    args = parser.parse_args(argv)

    _, report = run_pipeline(split=args.split)
    json_path, md_path = export_report(report, out_dir=args.out)

    print(_render_markdown(report))
    print(f"Exported JSON report: {json_path}")
    print(f"Exported Markdown report: {md_path}")
    return 0


def streamlit_app() -> None:
    """Render the interactive local Streamlit diagnostic dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="Portfolio Regime Explainer (Educational)",
        layout="wide",
    )

    st.warning(config.DISCLAIMER_SHORT)
    st.title("Portfolio Regime Explainer")
    st.caption(
        "Educational baseline dashboard comparing rolling historical VaR/ES and "
        "a volatility-threshold regime classifier on synthetic data."
    )

    with st.sidebar:
        st.header("Evaluation Controls")
        split: SplitName = st.selectbox(
            "Evaluation split (embargoed)",
            options=("test", "val"),
            index=0,
            help="Chronological split after applying the leading business-day embargo.",
        )
        st.markdown("---")
        st.write(f"**Dataset:** `{config.SAMPLE_DATA_PATH.name}` (synthetic)")
        st.write(f"**Seed:** `{config.SEED}`")
        st.write(f"**Embargo:** `{config.EMBARGO_DAYS}` business days")
        st.write(f"**VaR window:** `{config.VAR_WINDOW}` days ({int(config.VAR_ALPHA * 100)}%)")

    eval_frame, report = run_pipeline(split=split)
    metrics = report["metrics"]

    st.subheader(
        f"Baseline Metrics — `{report['split']}` "
        f"({report['period']['start']} to {report['period']['end']})"
    )

    metric_rows = [
        {"Metric": "Evaluated days (n_obs)", "Value": f"{int(metrics['n_obs'])}"},
        {"Metric": "Observed VaR breach rate", "Value": f"{metrics['var_breach_rate']:.4f}"},
        {"Metric": "Expected VaR breach rate", "Value": f"{metrics['expected_breach_rate']:.4f}"},
        {"Metric": "Kupiec POF LR statistic", "Value": f"{metrics['kupiec_lr']:.4f}"},
        {"Metric": "Kupiec POF p-value", "Value": f"{metrics['kupiec_p_value']:.4f}"},
        {"Metric": "Pinball loss (5% quantile)", "Value": f"{metrics['pinball_loss_q05']:.6f}"},
        {"Metric": "Regime balanced accuracy", "Value": f"{metrics['regime_balanced_accuracy']:.4f}"},
        {"Metric": "Regime F1 (stress class)", "Value": f"{metrics['regime_f1_stress']:.4f}"},
        {
            "Metric": "Max drawdown (descriptive only)",
            "Value": f"{metrics['max_drawdown_descriptive']:.4f}",
        },
    ]
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Daily Portfolio Return vs. Lagged VaR / ES")
        risk_chart = eval_frame[["portfolio_return", "var", "es"]].rename(
            columns={
                "portfolio_return": "Portfolio Return",
                "var": "Lagged 95% VaR",
                "es": "Lagged 95% ES",
            }
        )
        st.line_chart(risk_chart)

    with col_right:
        st.subheader("Latent True Regime vs. Volatility-Threshold Baseline")
        regime_chart = eval_frame[["regime_true", "regime_pred"]].rename(
            columns={
                "regime_true": "True Regime (0=calm, 1=stress)",
                "regime_pred": "Predicted Regime (baseline)",
            }
        )
        st.line_chart(regime_chart)

    with st.expander("Limitations & what to verify"):
        for assumption in report["assumptions"]:
            st.markdown(f"- {assumption}")
        st.markdown(
            "- **Failure cases:** Lagged rolling volatility reacts after a stress "
            "episode starts, and historical VaR cannot anticipate unseen tail shocks."
        )
        st.markdown(
            "- **Before relying on any output:** Consult `DISCLAIMER.md` and verify "
            "data origin, missing values, split boundaries, and independent reproduction."
        )

    json_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    md_bytes = _render_markdown(report).encode("utf-8")

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download JSON report",
            data=json_bytes,
            file_name=f"baseline_report_{split}.json",
            mime="application/json",
        )
    with dl_col2:
        st.download_button(
            label="Download Markdown report",
            data=md_bytes,
            file_name=f"baseline_report_{split}.md",
            mime="text/markdown",
        )


def _in_streamlit_runtime() -> bool:
    """Return True when executed inside an active Streamlit runtime."""
    try:
        from streamlit.runtime import exists as st_runtime_exists

        return bool(st_runtime_exists())
    except Exception:
        return False


def main() -> int:
    """Dispatch to CLI mode, Streamlit UI mode, or print a usage hint."""
    if "--cli" in sys.argv:
        return cli()
    if _in_streamlit_runtime():
        streamlit_app()
        return 0
    print(
        "Usage:\n"
        "  streamlit run app/main.py     # Launch interactive dashboard\n"
        "  python -m app.main --cli      # Run headless pipeline and export reports"
    )
    return 2


if __name__ == "__main__":
    if _in_streamlit_runtime():
        main()
    else:
        raise SystemExit(main())
