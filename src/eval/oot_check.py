"""Optional real-data out-of-time (OOT) sanity-check helper.

Runs the deterministic rolling VaR/ES baseline and a 1D causal Gaussian HMM on
a public daily index CSV (Stooq or FRED format) without affecting offline unit
tests or bundled synthetic-data reports.

Usage:
    python -m src.eval.oot_check --fetch [--source {stooq,fred}] [--out reports]
    python -m src.eval.oot_check --csv path/to/series.csv [--out reports]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.baseline import (
    fit_vol_threshold,
    rolling_historical_var_es,
    vol_threshold_regimes,
)
from src.eval.metrics import (
    kupiec_pof,
    max_drawdown,
    pinball_loss,
    var_breach_rate,
)
from src.models.regime_detector import GaussianHMM, align_states, mixture_var_es

PUBLIC_SOURCES: dict[str, dict[str, str]] = {
    "stooq": {
        "name": "Stooq S&P 500 daily index (^spx)",
        "url": "https://stooq.com/q/d/l/?s=^spx&i=d",
        "terms": "Educational / non-commercial use per Stooq terms.",
    },
    "fred": {
        "name": "FRED S&P 500 daily index (SP500)",
        "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
        "terms": "Subject to S&P Dow Jones Indices / FRED terms of use.",
    },
}


def _format_metric(value: float | None, fmt: str) -> str:
    """Format numeric metric values safely, rendering ``None`` as ``n/a``."""
    if value is None:
        return "n/a"
    return format(value, fmt)


def parse_public_series(df: pd.DataFrame) -> pd.Series:
    """Parse a Stooq- or FRED-formatted daily price CSV into simple returns.

    Accepts ``(Date, Close)`` (Stooq) or ``(DATE/observation_date, SP500/VALUE)``
    (FRED) schemas case-insensitively, drops non-numeric rows (such as FRED
    ``"."`` placeholders), sorts chronologically, and computes simple daily
    returns via ``pct_change()``.

    Args:
        df: Raw DataFrame read from a public index CSV.

    Returns:
        Sorted float64 Series of daily simple returns indexed by ``date``.

    Raises:
        ValueError: If date/value columns cannot be identified or insufficient
            valid rows remain.
    """
    col_map = {str(col).strip().lower(): col for col in df.columns}
    date_col = next(
        (col_map[c] for c in ("date", "observation_date") if c in col_map),
        None,
    )
    value_col = next(
        (col_map[c] for c in ("close", "sp500", "value", "adj close") if c in col_map),
        None,
    )
    if date_col is None or value_col is None:
        raise ValueError(
            f"Unsupported CSV columns {list(df.columns)}. Expected a date column "
            "(Date/DATE/observation_date) and value column (Close/SP500/VALUE)."
        )

    parsed = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "close": pd.to_numeric(df[value_col], errors="coerce"),
        }
    ).dropna()
    parsed = parsed.loc[parsed["close"] > 0.0]
    parsed = parsed.sort_values("date", kind="mergesort").drop_duplicates(
        subset=["date"], keep="last"
    )
    if len(parsed) < 2:
        raise ValueError("Not enough valid positive price rows to compute returns.")

    prices = pd.Series(
        parsed["close"].to_numpy(dtype="float64"),
        index=pd.DatetimeIndex(parsed["date"]),
        name="close",
    )
    returns = prices.pct_change().dropna().astype("float64")
    returns = returns.loc[np.isfinite(returns.to_numpy(dtype="float64"))]
    returns.name = "return"
    returns.index.name = "date"
    if returns.empty:
        raise ValueError("No finite daily returns computed from input CSV.")
    return returns


def _oot_metrics(
    returns: pd.Series,
    var: pd.Series,
    regime_pred: pd.Series,
) -> dict[str, float]:
    """Compute calibration and switching diagnostics without ground-truth regimes."""
    r = returns.to_numpy(dtype="float64")
    v = var.to_numpy(dtype="float64")
    yp = regime_pred.to_numpy(dtype="int64")
    n_obs = int(r.size)
    breaches = int(np.sum(r < v))
    pof = kupiec_pof(breaches=breaches, n=n_obs, alpha=config.VAR_ALPHA)
    pred_switches = int(np.sum(yp[1:] != yp[:-1])) if n_obs > 1 else 0
    switch_rate = float(pred_switches / (n_obs - 1)) if n_obs > 1 else 0.0
    return {
        "n_obs": float(n_obs),
        "var_breach_rate": var_breach_rate(r, v),
        "expected_breach_rate": float(1.0 - config.VAR_ALPHA),
        "kupiec_lr": pof["lr"],
        "kupiec_p_value": pof["p_value"],
        "pinball_loss_q05": pinball_loss(r, v, q=1.0 - config.VAR_ALPHA),
        "max_drawdown_descriptive": max_drawdown(r),
        "stress_share_pred": float(np.mean(yp)),
        "pred_switches": float(pred_switches),
        "switch_rate_pred": switch_rate,
    }


def run_oot_evaluation(
    returns: pd.Series,
    *,
    source_name: str,
    source_url: str,
    retrieval_date: str,
) -> dict[str, Any]:
    """Evaluate baseline vs. 1D causal Gaussian HMM on an out-of-time split.

    Uses a chronological 70% train / 30% OOT test split with
    ``config.EMBARGO_DAYS`` leading business days dropped from the test window.

    Args:
        returns: Daily simple return Series indexed by ``date``.
        source_name: Human-readable dataset description.
        source_url: Origin URL or local path identifier.
        retrieval_date: ISO UTC retrieval/run date string.

    Returns:
        JSON-serializable OOT report dictionary.
    """
    if len(returns) < config.VAR_WINDOW + config.EMBARGO_DAYS + 40:
        raise ValueError(
            f"Need at least {config.VAR_WINDOW + config.EMBARGO_DAYS + 40} daily "
            f"returns for OOT check, got {len(returns)}."
        )

    split_pos = int(math.floor(len(returns) * 0.70))
    train_ret = returns.iloc[:split_pos]
    test_start_pos = split_pos + config.EMBARGO_DAYS
    test_index = returns.index[test_start_pos:]
    if len(test_index) == 0:
        raise ValueError("OOT test window is empty after embargo.")

    # Baseline (rolling 60d historical VaR/ES + train-fitted 20d vol threshold)
    base_var_es = rolling_historical_var_es(
        returns,
        window=config.VAR_WINDOW,
        alpha=config.VAR_ALPHA,
    )
    vol_thresh = fit_vol_threshold(
        train_ret,
        vol_window=config.REGIME_VOL_WINDOW,
        quantile=config.REGIME_VOL_QUANTILE,
    )
    base_regime = vol_threshold_regimes(
        returns,
        threshold=vol_thresh,
        vol_window=config.REGIME_VOL_WINDOW,
    )
    base_df = pd.DataFrame(
        {
            "return": returns,
            "var": base_var_es["var"],
            "es": base_var_es["es"],
            "regime_pred": base_regime,
        }
    ).reindex(test_index).dropna()
    if base_df.empty:
        raise ValueError("Baseline OOT evaluation slice is empty after warmup.")
    eval_idx = base_df.index

    # 1D causal Gaussian HMM fitted strictly on train_ret
    x_train = train_ret.to_numpy(dtype="float64")[:, None]
    x_all = returns.to_numpy(dtype="float64")[:, None]
    hmm = GaussianHMM(
        n_states=config.HMM_N_STATES,
        n_init=config.HMM_N_INIT,
        max_iter=config.HMM_MAX_ITER,
        tol=config.HMM_TOL,
        reg_covar=config.HMM_REG_COVAR,
        seed=config.SEED,
    ).fit(x_train)
    assert hmm.params_ is not None
    aligned_params, perm = align_states(hmm.params_, weights=np.array([1.0], dtype="float64"))
    hmm.params_ = aligned_params

    state_means = aligned_params.means[:, 0]
    state_stds = np.sqrt(np.maximum(aligned_params.covars[:, 0, 0], 1e-18))
    pi_next = hmm.predict_proba_next(x_all)
    hmm_var, _ = mixture_var_es(
        pi=pi_next,
        means=state_means,
        stds=state_stds,
        alpha=config.VAR_ALPHA,
    )
    hmm_pred = (pi_next[:, 1] > config.HMM_STRESS_PROB_THRESHOLD).astype("int64")
    hmm_df = pd.DataFrame(
        {
            "return": returns.to_numpy(dtype="float64"),
            "var": hmm_var,
            "regime_pred": hmm_pred,
        },
        index=returns.index,
    ).reindex(eval_idx)
    if hmm_df.isna().any().any():
        raise ValueError("HMM OOT evaluation slice contains NaN values.")

    return {
        "project": "Portfolio Regime Explainer",
        "status": "completed",
        "source": {
            "name": source_name,
            "url": source_url,
            "retrieval_date": retrieval_date,
        },
        "train_period": {
            "start": train_ret.index.min().strftime("%Y-%m-%d"),
            "end": train_ret.index.max().strftime("%Y-%m-%d"),
            "n_obs": int(len(train_ret)),
        },
        "test_period": {
            "start": eval_idx.min().strftime("%Y-%m-%d"),
            "end": eval_idx.max().strftime("%Y-%m-%d"),
            "n_obs": int(len(eval_idx)),
        },
        "embargo_days": config.EMBARGO_DAYS,
        "seed": config.SEED,
        "hmm_fit": {
            "converged": bool(aligned_params.converged),
            "n_iter": int(aligned_params.n_iter),
            "log_likelihood": float(aligned_params.log_likelihood),
            "permutation": list(perm),
            "calm_vol": float(state_stds[0]),
            "stress_vol": float(state_stds[1]),
        },
        "models": {
            "baseline": _oot_metrics(
                base_df["return"],
                base_df["var"],
                base_df["regime_pred"],
            ),
            "hmm": _oot_metrics(
                hmm_df["return"],
                hmm_df["var"],
                hmm_df["regime_pred"],
            ),
        },
        "caveats": [
            "No ground-truth regime labels exist in real market data, so balanced accuracy, stress F1, and onset lag are omitted.",
            "Real asset returns exhibit fat tails, jumps, skewness, and structural breaks that violate conditionally Gaussian HMM assumptions.",
            "Educational diagnostic only: no return promises, trading signals, or personalized investment advice.",
        ],
        "disclaimer": config.DISCLAIMER_SHORT,
    }


def fetch_csv_from_url(url: str, timeout: float = 10.0) -> pd.DataFrame:
    """Fetch a public daily index CSV from an explicit HTTPS/HTTP URL.

    Args:
        url: Direct URL to a CSV file (e.g. a vetted GitHub raw CSV link).
        timeout: HTTP timeout in seconds.

    Returns:
        Raw DataFrame parsed from the CSV payload.
    """
    if not (url.startswith("https://") or url.startswith("http://")):
        raise ValueError(f"Only http(s) URLs are supported, got {url!r}.")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "portfolio-regime-explainer-educational-oot/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw_bytes = resp.read()
    text = raw_bytes.decode("utf-8", errors="replace")
    return pd.read_csv(io.StringIO(text))


def fetch_public_csv(source: str, timeout: float = 10.0) -> tuple[pd.DataFrame, str]:
    """Fetch a public daily index CSV from Stooq or FRED.

    Args:
        source: Source key (``"stooq"`` or ``"fred"``).
        timeout: HTTP timeout in seconds.

    Returns:
        Tuple ``(raw_dataframe, source_url)``.
    """
    if source not in PUBLIC_SOURCES:
        raise ValueError(f"Unsupported source {source!r}. Choose from {list(PUBLIC_SOURCES)}.")
    url = PUBLIC_SOURCES[source]["url"]
    return fetch_csv_from_url(url, timeout=timeout), url


def render_oot_markdown(report: dict[str, Any]) -> str:
    """Render an OOT check report dictionary (completed or skipped) as Markdown."""
    lines = [
        "# Optional Real-Data Out-of-Time (OOT) Check Report",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
        "",
        f"- **Status:** `{report['status']}`",
        f"- **Source:** {report['source']['name']}",
        f"- **URL / Path:** `{report['source']['url']}`",
        f"- **Retrieval date (UTC):** `{report['source']['retrieval_date']}`",
    ]
    if report["status"] != "completed":
        lines.extend(
            [
                f"- **Reason skipped:** {report.get('reason', 'Unavailable')}",
                "",
                "The synthetic-data test suite and CLI baseline/comparison/ablation "
                "reports remain 100% reproducible offline.",
                "",
            ]
        )
        return "\n".join(lines)

    base = report["models"]["baseline"]
    hmm = report["models"]["hmm"]
    rows = [
        ("n_obs", ".0f"),
        ("var_breach_rate", ".4f"),
        ("expected_breach_rate", ".4f"),
        ("kupiec_lr", ".4f"),
        ("kupiec_p_value", ".4f"),
        ("pinball_loss_q05", ".6f"),
        ("max_drawdown_descriptive", ".4f"),
        ("stress_share_pred", ".4f"),
        ("pred_switches", ".0f"),
        ("switch_rate_pred", ".4f"),
    ]
    lines.extend(
        [
            f"- **Train period:** `{report['train_period']['start']}` to `{report['train_period']['end']}` (`n_obs = {report['train_period']['n_obs']}`)",
            f"- **OOT test period:** `{report['test_period']['start']}` to `{report['test_period']['end']}` (`n_obs = {report['test_period']['n_obs']}`)",
            f"- **Embargo days:** `{report['embargo_days']}` | **Seed:** `{report['seed']}`",
            "",
            "## OOT Metrics Comparison (Single Real Series, No Ground-Truth Regimes)",
            "",
            "| Metric | Baseline | 1D Gaussian HMM |",
            "| :--- | ---: | ---: |",
        ]
    )
    for key, fmt in rows:
        lines.append(
            f"| `{key}` | `{_format_metric(base.get(key), fmt)}` | "
            f"`{_format_metric(hmm.get(key), fmt)}` |"
        )
    lines.extend(["", "## Caveats", ""])
    for caveat in report["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    return "\n".join(lines)


def export_oot_report(
    report: dict[str, Any],
    out_dir: Path | str,
    stem: str = "oot_report",
) -> tuple[Path, Path]:
    """Export the OOT report as deterministic JSON and Markdown files."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / f"{stem}.json"
    md_path = target_dir / f"{stem}.md"
    json_text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    json_path.write_text(json_text, encoding="utf-8", newline="\n")
    md_path.write_text(render_oot_markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the optional real-data OOT check."""
    parser = argparse.ArgumentParser(
        description="Optional real-data out-of-time (OOT) sanity check (non-blocking)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Path to a local Stooq- or FRED-formatted CSV file.",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Attempt to fetch a public daily index CSV over HTTPS (skips cleanly if offline).",
    )
    parser.add_argument(
        "--source",
        choices=("stooq", "fred"),
        default="stooq",
        help="Public CSV source when using --fetch (default: stooq).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Direct URL to a vetted public or GitHub-hosted raw CSV file (skips cleanly if offline).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.REPORT_DIR,
        help="Output directory for oot_report.json and oot_report.md.",
    )
    args = parser.parse_args(argv)

    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if args.csv is None and not args.fetch and args.url is None:
        print(
            "Usage:\n"
            "  python -m src.eval.oot_check --fetch --source stooq\n"
            "  python -m src.eval.oot_check --url https://raw.githubusercontent.com/<org>/<repo>/main/series.csv\n"
            "  python -m src.eval.oot_check --csv path/to/series.csv"
        )
        return 0

    if args.csv is not None:
        raw_df = pd.read_csv(args.csv)
        returns = parse_public_series(raw_df)
        report = run_oot_evaluation(
            returns,
            source_name=f"Local CSV ({args.csv.name})",
            source_url=str(args.csv),
            retrieval_date=today,
        )
    elif args.url is not None:
        try:
            raw_df = fetch_csv_from_url(args.url)
            returns = parse_public_series(raw_df)
            report = run_oot_evaluation(
                returns,
                source_name="Custom public CSV URL",
                source_url=args.url,
                retrieval_date=today,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            report = {
                "project": "Portfolio Regime Explainer",
                "status": "skipped_offline",
                "source": {
                    "name": "Custom public CSV URL",
                    "url": args.url,
                    "retrieval_date": today,
                },
                "reason": f"Live fetch unavailable ({type(exc).__name__}: {exc}).",
                "disclaimer": config.DISCLAIMER_SHORT,
            }
    else:
        meta = PUBLIC_SOURCES[args.source]
        try:
            raw_df, url = fetch_public_csv(args.source)
            returns = parse_public_series(raw_df)
            report = run_oot_evaluation(
                returns,
                source_name=meta["name"],
                source_url=url,
                retrieval_date=today,
            )
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as exc:
            report = {
                "project": "Portfolio Regime Explainer",
                "status": "skipped_offline",
                "source": {
                    "name": meta["name"],
                    "url": meta["url"],
                    "retrieval_date": today,
                },
                "reason": f"Live fetch unavailable ({type(exc).__name__}: {exc}).",
                "disclaimer": config.DISCLAIMER_SHORT,
            }

    json_path, md_path = export_oot_report(report, out_dir=args.out)
    print(render_oot_markdown(report))
    print(f"Exported OOT JSON report: {json_path}")
    print(f"Exported OOT Markdown report: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
