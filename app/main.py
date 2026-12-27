"""Minimal runnable entrypoint supporting both Streamlit UI and headless CLI mode.

Usage:
    streamlit run app/main.py
    python -m app.main --cli --split test
"""

from __future__ import annotations

import argparse
import base64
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
from src.eval.ablation import (  # noqa: E402
    export_ablation,
    render_ablation_markdown,
    run_ablation,
)
from src.eval.compare import (  # noqa: E402
    export_comparison,
    render_comparison_markdown,
    run_comparison,
)
from src.eval.metrics import _render_markdown, build_report, evaluate, export_report  # noqa: E402
from src.models.regime_detector import fit_regime_detector  # noqa: E402

LOGO_PATH: Path = PROJECT_ROOT / "app" / "assets" / "logo.svg"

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
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also compare Baseline vs. Gaussian HMM and export comparison reports.",
    )
    args = parser.parse_args(argv)

    _, report = run_pipeline(split=args.split)
    json_path, md_path = export_report(report, out_dir=args.out)

    print(_render_markdown(report))
    print(f"Exported JSON report: {json_path}")
    print(f"Exported Markdown report: {md_path}")

    if args.compare:
        comp_report = run_comparison(split=args.split)
        comp_json, comp_md = export_comparison(comp_report, out_dir=args.out)
        print("\n" + render_comparison_markdown(comp_report))
        print(f"Exported comparison JSON report: {comp_json}")
        print(f"Exported comparison Markdown report: {comp_md}")

        ablation_report = run_ablation()
        abl_json, abl_md = export_ablation(ablation_report, out_dir=args.out)
        print("\n" + render_ablation_markdown(ablation_report))
        print(f"Exported ablation JSON report: {abl_json}")
        print(f"Exported ablation Markdown report: {abl_md}")
    return 0


def _load_logo_html(width: int = 72) -> str:
    """Return an inline base64 ``<img>`` tag for the local SVG logo."""
    if not LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded}" '
        f'width="{width}" alt="Portfolio Regime Explainer logo">'
    )


def _render_line_chart(
    df: pd.DataFrame,
    y_title: str,
    height: int = 320,
) -> None:
    """Render a line chart with clean axis padding and top legend via Altair.

    Falls back to ``st.line_chart`` if Altair cannot be imported.
    """
    import streamlit as st

    try:
        import altair as alt

        long_df = df.reset_index()
        date_col = long_df.columns[0]
        melted = long_df.melt(id_vars=[date_col], var_name="Series", value_name="Value")
        chart = (
            alt.Chart(melted)
            .mark_line(strokeWidth=1.8)
            .encode(
                x=alt.X(
                    f"{date_col}:T",
                    title="Date",
                    axis=alt.Axis(titlePadding=12, labelPadding=6, labelAngle=0),
                ),
                y=alt.Y(
                    "Value:Q",
                    title=y_title,
                    axis=alt.Axis(titlePadding=12, labelPadding=6),
                ),
                color=alt.Color(
                    "Series:N",
                    legend=alt.Legend(orient="top", title=None, columns=2),
                ),
                tooltip=[
                    alt.Tooltip(f"{date_col}:T", title="Date"),
                    alt.Tooltip("Series:N", title="Series"),
                    alt.Tooltip("Value:Q", title="Value", format=".6f"),
                ],
            )
            .properties(
                height=height,
                padding={"left": 14, "right": 14, "top": 12, "bottom": 18},
            )
            .interactive()
        )
        st.altair_chart(chart, use_container_width=True)
    except ImportError:
        st.line_chart(df)


def streamlit_app() -> None:
    """Render the interactive local Streamlit diagnostic dashboard."""
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _cached_comparison(selected_split: SplitName) -> dict[str, Any]:
        return run_comparison(split=selected_split)

    @st.cache_data(show_spinner=False)
    def _cached_hmm_frame(eval_dates: tuple[str, ...]) -> pd.DataFrame:
        prices = load_prices()
        res = fit_regime_detector(prices, seed=config.SEED)
        idx = pd.DatetimeIndex(pd.to_datetime(list(eval_dates)))
        return res.frame.reindex(idx)[["regime_true", "p_stress"]]

    st.set_page_config(
        page_title="Portfolio Regime Explainer (Educational)",
        layout="wide",
    )

    st.warning(config.DISCLAIMER_SHORT)

    logo_html = _load_logo_html(width=72)
    head_col1, head_col2 = st.columns([1, 10])
    with head_col1:
        if logo_html:
            st.markdown(logo_html, unsafe_allow_html=True)
    with head_col2:
        st.title("Portfolio Regime Explainer")
        st.caption(
            "Educational dashboard comparing deterministic risk/regime baselines "
            "and a causal Gaussian HMM on synthetic data."
        )

    with st.sidebar:
        sidebar_logo = _load_logo_html(width=56)
        if sidebar_logo:
            st.markdown(sidebar_logo, unsafe_allow_html=True)
        st.header("Evaluation Controls")
        split: SplitName = st.selectbox(
            "Evaluation split (embargoed)",
            options=("test", "val"),
            index=0,
            help="Chronological split after applying the leading business-day embargo.",
        )
        print_mode: bool = st.toggle(
            "Print / screenshot-friendly layout",
            value=False,
            help="Stacks charts in one column, expands caveat panels, and adds print CSS.",
        )
        show_md_summary: bool = st.toggle(
            "Show Markdown report summary",
            value=False,
            help="Displays the formatted Markdown baseline, comparison, and ablation summaries.",
        )
        st.markdown("---")
        st.write(f"**Dataset:** `{config.SAMPLE_DATA_PATH.name}` (synthetic)")
        st.write(f"**Seed:** `{config.SEED}`")
        st.write(f"**Embargo:** `{config.EMBARGO_DAYS}` business days")
        st.write(f"**VaR window:** `{config.VAR_WINDOW}` days ({int(config.VAR_ALPHA * 100)}%)")

    if print_mode:
        st.markdown(
            """
            <style>
            @media print {
                section[data-testid="stSidebar"],
                header[data-testid="stHeader"],
                div[data-testid="stToolbar"],
                button[kind="secondary"] { display: none !important; }
                .block-container { padding: 1rem 1.2rem !important; max-width: 100% !important; }
                div[data-testid="stVerticalBlock"] > div { break-inside: avoid; }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

    eval_frame, report = run_pipeline(split=split)
    comp_report = _cached_comparison(split)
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

    risk_chart = eval_frame[["portfolio_return", "var", "es"]].rename(
        columns={
            "portfolio_return": "Portfolio Return",
            "var": "Lagged 95% VaR",
            "es": "Lagged 95% ES",
        }
    )
    regime_chart = eval_frame[["regime_true", "regime_pred"]].rename(
        columns={
            "regime_true": "True Regime (0=calm, 1=stress)",
            "regime_pred": "Predicted Regime (baseline)",
        }
    )
    if print_mode:
        st.subheader("Daily Portfolio Return vs. Lagged VaR / ES")
        _render_line_chart(risk_chart, y_title="Daily Return", height=320)
        st.subheader("Latent True Regime vs. Volatility-Threshold Baseline")
        _render_line_chart(regime_chart, y_title="Regime (0=calm, 1=stress)", height=280)
    else:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Daily Portfolio Return vs. Lagged VaR / ES")
            _render_line_chart(risk_chart, y_title="Daily Return", height=320)
        with col_right:
            st.subheader("Latent True Regime vs. Volatility-Threshold Baseline")
            _render_line_chart(regime_chart, y_title="Regime (0=calm, 1=stress)", height=320)

    st.subheader("Baseline vs. Gaussian HMM (same embargoed split)")
    base_m = comp_report["models"]["baseline"]
    hmm_m = comp_report["models"]["hmm"]
    comp_specs = [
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
    comp_rows = [
        {
            "Metric": key,
            "Baseline": "n/a" if base_m.get(key) is None else format(base_m[key], fmt),
            "Gaussian HMM": "n/a" if hmm_m.get(key) is None else format(hmm_m[key], fmt),
        }
        for key, fmt in comp_specs
    ]
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    hmm_diag = comp_report.get("hmm_diagnostics")
    if hmm_diag is not None:
        pers = hmm_diag["transition_persistence"]
        st.caption(
            "HMM v1 calibration & persistence (train-fitted Markov matrix; "
            "HMM v2 was rolled back under the pre-registered guard):"
        )
        diag_cols = st.columns(5)
        diag_cols[0].metric("Brier P(stress)", f"{hmm_diag['brier_p_stress']:.4f}")
        diag_cols[1].metric("5-bin ECE", f"{hmm_diag['ece_p_stress_5bin']:.4f}")
        diag_cols[2].metric("Mean Calm Dur.", f"{pers['expected_calm_duration_days']:.1f} d")
        diag_cols[3].metric("Mean Stress Dur.", f"{pers['expected_stress_duration_days']:.1f} d")
        diag_cols[4].metric("Stationary Stress", f"{pers['stationary_stress_share']:.1%}")

    date_keys = tuple(dt.strftime("%Y-%m-%d") for dt in eval_frame.index)
    hmm_prob_df = _cached_hmm_frame(date_keys).rename(
        columns={
            "regime_true": "True Regime (0=calm, 1=stress)",
            "p_stress": "HMM Predictive P(stress | t-1)",
        }
    )
    st.subheader("Gaussian HMM Predictive Stress Probability vs. True Regime")
    _render_line_chart(hmm_prob_df, y_title="Probability / Regime", height=300)

    with st.expander("Limitations, Failure Modes & Stress Caveats", expanded=print_mode):
        for note in comp_report["limitations"]:
            st.markdown(f"- {note}")
        st.markdown(
            "- **Before relying on any output:** Consult `DISCLAIMER.md` and verify "
            "data origin, missing values, split boundaries, and independent reproduction."
        )

    with st.expander("Ablation: Baseline vs. HMM v1 vs. HMM v2", expanded=print_mode):
        ablation_path = config.REPORT_DIR / "ablation_report.json"
        if ablation_path.exists():
            abl_data = json.loads(ablation_path.read_text(encoding="utf-8"))
            abl_base = abl_data["test"]["baseline"]
            abl_v1 = abl_data["test"]["hmm_v1"]
            abl_v2 = abl_data["test"]["hmm_v2"]
            abl_specs = [
                ("var_breach_rate", ".4f"),
                ("expected_breach_rate", ".4f"),
                ("kupiec_lr", ".4f"),
                ("kupiec_p_value", ".4f"),
                ("pinball_loss_q05", ".6f"),
                ("regime_balanced_accuracy", ".4f"),
                ("regime_f1_stress", ".4f"),
                ("max_drawdown_descriptive", ".4f"),
                ("pred_switches", ".0f"),
                ("switch_rate_pred", ".4f"),
                ("stress_onsets", ".0f"),
                ("onsets_detected", ".0f"),
                ("mean_detection_lag_days", ".2f"),
                ("brier_p_stress", ".4f"),
            ]
            abl_rows = [
                {
                    "Metric": key,
                    "Baseline": "n/a" if abl_base.get(key) is None else format(abl_base[key], fmt),
                    "HMM v1": "n/a" if abl_v1.get(key) is None else format(abl_v1[key], fmt),
                    "HMM v2": "n/a" if abl_v2.get(key) is None else format(abl_v2[key], fmt),
                }
                for key, fmt in abl_specs
            ]
            st.dataframe(pd.DataFrame(abl_rows), use_container_width=True, hide_index=True)
            st.markdown(f"**Decision:** {abl_data['decision']['verdict']}")
            for caveat in abl_data["caveats"]:
                st.markdown(f"- {caveat}")
        else:
            st.info("Run python -m app.main --cli --compare to generate the ablation report.")

    if show_md_summary:
        st.markdown("---")
        st.header("Markdown Report Summary")
        st.markdown(_render_markdown(report))
        st.markdown("---")
        st.markdown(render_comparison_markdown(comp_report))
        ablation_md_path = config.REPORT_DIR / "ablation_report.md"
        if ablation_md_path.exists():
            st.markdown("---")
            st.markdown(ablation_md_path.read_text(encoding="utf-8"))

    json_bytes = (
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    md_bytes = _render_markdown(report).encode("utf-8")
    comp_json_bytes = (
        json.dumps(comp_report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    comp_md_bytes = render_comparison_markdown(comp_report).encode("utf-8")

    dl_col1, dl_col2, dl_col3, dl_col4 = st.columns(4)
    with dl_col1:
        st.download_button(
            label="Baseline JSON",
            data=json_bytes,
            file_name=f"baseline_report_{split}.json",
            mime="application/json",
        )
    with dl_col2:
        st.download_button(
            label="Baseline Markdown",
            data=md_bytes,
            file_name=f"baseline_report_{split}.md",
            mime="text/markdown",
        )
    with dl_col3:
        st.download_button(
            label="Comparison JSON",
            data=comp_json_bytes,
            file_name=f"comparison_report_{split}.json",
            mime="application/json",
        )
    with dl_col4:
        st.download_button(
            label="Comparison Markdown",
            data=comp_md_bytes,
            file_name=f"comparison_report_{split}.md",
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
