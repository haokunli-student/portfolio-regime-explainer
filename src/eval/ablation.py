"""Multi-seed stability audit, validation-only selection, and ablation reporting.

Implements a strict train-fit / validation-select / test-once protocol:
- Every candidate HMM is fitted **strictly** on the training split (2019–2020).
- Regularization, transition smoothing, and hysteresis thresholds are selected
  using **only** the embargoed validation split (2021).
- The embargoed test split (2022) is evaluated once, after selection, as a
  pre-registered keep/rollback guard.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from src import config
from src.baseline import run_baseline
from src.data_loader import load_prices, time_split
from src.eval.metrics import brier_score, evaluate, regime_switch_diagnostics
from src.models.regime_detector import apply_hysteresis, fit_regime_detector

InitStrategy = Literal["quantile", "random"]


def _format_metric(value: float | None, fmt: str) -> str:
    """Format numeric values safely, rendering ``None`` as ``n/a``."""
    if value is None:
        return "n/a"
    return format(value, fmt)


def _v1_config() -> dict[str, Any]:
    """Return the frozen Day 3–6 HMM v1 configuration dictionary."""
    return {
        "reg_covar": float(config.HMM_REG_COVAR),
        "trans_pseudocount": 0.0,
        "threshold_on": float(config.HMM_STRESS_PROB_THRESHOLD),
        "threshold_off": float(config.HMM_STRESS_PROB_THRESHOLD),
    }


def _eval_frame_metrics(frame: pd.DataFrame) -> dict[str, float | None]:
    """Compute core evaluation, switching diagnostics, and optional Brier score."""
    metrics: dict[str, float | None] = {
        **evaluate(frame, alpha=config.VAR_ALPHA),
        **regime_switch_diagnostics(frame["regime_true"], frame["regime_pred"]),
    }
    if "p_stress" in frame.columns:
        metrics["brier_p_stress"] = brier_score(frame["regime_true"], frame["p_stress"])
    else:
        metrics["brier_p_stress"] = None
    return metrics


def _threshold_pairs() -> list[tuple[float, float]]:
    """Enumerate valid causal hysteresis pairs ``(threshold_on, threshold_off)``."""
    pairs: list[tuple[float, float]] = []
    for t_on in config.ABLATION_THRESHOLD_ON_GRID:
        for t_off in config.ABLATION_THRESHOLD_OFF_GRID:
            if t_off <= t_on:
                pairs.append((float(t_on), float(t_off)))
    return pairs


def _selection_objective(metrics: dict[str, float | None]) -> float:
    """Evaluate the pre-registered validation objective ``J``."""
    f1_val = float(metrics["regime_f1_stress"] or 0.0)
    raw_lag = metrics["mean_detection_lag_days"]
    lag = (
        float(raw_lag)
        if raw_lag is not None
        else float(config.SELECTION_MISSING_LAG_PENALTY)
    )
    n_obs = float(metrics["n_obs"] or 0.0)
    true_switches = float(metrics["true_switches"] or 0.0)
    switch_rate_true = true_switches / (n_obs - 1.0) if n_obs > 1.0 else 0.0
    switch_rate_pred = float(metrics["switch_rate_pred"] or 0.0)
    excess_switch = max(0.0, switch_rate_pred - switch_rate_true)
    return (
        f1_val
        - config.SELECTION_LAG_WEIGHT * lag
        - config.SELECTION_SWITCH_WEIGHT * excess_switch
    )


def _candidate_rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Deterministic tie-breaking key for ranking feasible validation candidates."""
    cfg = row["config"]
    dist_half = abs(cfg["threshold_on"] - 0.5) + abs(cfg["threshold_off"] - 0.5)
    return (
        -round(float(row["objective_j"]), 12),
        float(cfg["reg_covar"]),
        float(cfg["trans_pseudocount"]),
        round(float(dist_half), 12),
        -float(cfg["threshold_on"]),
    )


def run_seed_audit(
    prices: pd.DataFrame,
    seeds: tuple[int, ...] = config.AUDIT_SEEDS,
    init_strategies: tuple[InitStrategy, ...] = ("quantile", "random"),
) -> dict[str, Any]:
    """Audit EM convergence, log-likelihood spread, and label stability across seeds.

    Fits strictly on the training split (2019–2020) for each seed and
    initialization strategy.

    Args:
        prices: Validated long-format price/return DataFrame.
        seeds: Deterministic tuple of integer seeds to audit.
        init_strategies: Initialization modes to compare.

    Returns:
        Structured dictionary with per-seed records and summary statistics.
    """
    train_end = pd.Timestamp(config.TRAIN_END)
    train_prices = prices.loc[prices["date"] <= train_end].copy()
    train_idx = time_split(train_prices).train["date"].drop_duplicates().sort_values()

    result: dict[str, Any] = {
        "seeds": [int(s) for s in seeds],
        "strategies": {},
    }

    for strategy in init_strategies:
        runs: list[dict[str, Any]] = []
        raw_results: dict[int, Any] = {}
        for seed in seeds:
            res = fit_regime_detector(
                train_prices,
                seed=int(seed),
                init_strategy=strategy,
            )
            raw_results[int(seed)] = res

        ref_seed = config.SEED if config.SEED in raw_results else int(seeds[0])
        ref_res = raw_results[ref_seed]
        ref_pred = ref_res.frame.loc[train_idx, "regime_pred"].to_numpy()
        ref_means = ref_res.params.means

        lls: list[float] = []
        calm_vols: list[float] = []
        stress_vols: list[float] = []
        trans_diags: list[list[float]] = []
        consistencies: list[float] = []
        max_mean_diffs: list[float] = []

        for seed in seeds:
            s_int = int(seed)
            res = raw_results[s_int]
            pred_arr = res.frame.loc[train_idx, "regime_pred"].to_numpy()
            consistency = float(np.mean(pred_arr == ref_pred))
            mean_diff = float(np.max(np.abs(res.params.means - ref_means)))
            diag = [float(res.params.transmat[k, k]) for k in range(config.HMM_N_STATES)]

            lls.append(float(res.params.log_likelihood))
            calm_vols.append(float(res.calm_portfolio_vol))
            stress_vols.append(float(res.stress_portfolio_vol))
            trans_diags.append(diag)
            consistencies.append(consistency)
            max_mean_diffs.append(mean_diff)

            runs.append(
                {
                    "seed": s_int,
                    "log_likelihood": float(res.params.log_likelihood),
                    "n_iter": int(res.params.n_iter),
                    "converged": bool(res.params.converged),
                    "permutation": list(res.permutation),
                    "train_label_agreement": float(res.train_label_agreement),
                    "calm_vol": float(res.calm_portfolio_vol),
                    "stress_vol": float(res.stress_portfolio_vol),
                    "label_consistency_vs_seed42": consistency,
                }
            )

        ll_arr = np.asarray(lls, dtype="float64")
        diag_arr = np.asarray(trans_diags, dtype="float64")
        result["strategies"][strategy] = {
            "reference_seed": int(ref_seed),
            "runs": runs,
            "summary": {
                "ll_min": float(np.min(ll_arr)),
                "ll_max": float(np.max(ll_arr)),
                "ll_range": float(np.max(ll_arr) - np.min(ll_arr)),
                "ll_std": float(np.std(ll_arr, ddof=0)),
                "min_label_consistency": float(np.min(consistencies)),
                "max_abs_mean_diff": float(np.max(max_mean_diffs)),
                "std_calm_vol": float(np.std(calm_vols, ddof=0)),
                "std_stress_vol": float(np.std(stress_vols, ddof=0)),
                "std_transmat_diag": [float(v) for v in np.std(diag_arr, axis=0, ddof=0)],
                "all_stress_vol_gt_calm": bool(
                    all(sv > cv for sv, cv in zip(stress_vols, calm_vols))
                ),
            },
        }
    return result


def run_selection(
    prices: pd.DataFrame,
    val_index: pd.DatetimeIndex,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select HMM v2 hyperparameters strictly using the validation index.

    Truncates input prices at ``val_index.max()`` before fitting/predicting so
    test-period observations cannot influence selection in any way.

    Args:
        prices: Validated long-format price/return DataFrame.
        val_index: Embargoed validation ``DatetimeIndex``.

    Returns:
        Tuple ``(selected_config, candidate_rows)`` where ``candidate_rows`` is
        sorted by feasibility and deterministic rank.
    """
    if val_index.empty:
        raise ValueError("val_index must be non-empty for validation selection.")

    val_cutoff = val_index.max()
    prices_no_test = prices.loc[prices["date"] <= val_cutoff].copy()
    threshold_pairs = _threshold_pairs()
    v1_cfg = _v1_config()

    # Cache the 9 (reg_covar, trans_pseudocount) model fits once.
    fitted_cache: dict[tuple[float, float], pd.DataFrame] = {}
    for reg_covar in config.ABLATION_REG_COVAR_GRID:
        for kappa in config.ABLATION_TRANS_PSEUDOCOUNT_GRID:
            res = fit_regime_detector(
                prices_no_test,
                seed=config.SEED,
                reg_covar=float(reg_covar),
                trans_pseudocount=float(kappa),
                init_strategy="quantile",
            )
            fitted_cache[(float(reg_covar), float(kappa))] = res.frame

    # Evaluate v1 on validation to establish feasibility F1 floor.
    v1_base_frame = fitted_cache[(v1_cfg["reg_covar"], v1_cfg["trans_pseudocount"])].copy()
    v1_base_frame["regime_pred"] = apply_hysteresis(
        v1_base_frame["p_stress"].to_numpy(dtype="float64"),
        threshold_on=v1_cfg["threshold_on"],
        threshold_off=v1_cfg["threshold_off"],
    )
    v1_val_metrics = _eval_frame_metrics(v1_base_frame.reindex(val_index))
    f1_floor = float(v1_val_metrics["regime_f1_stress"] or 0.0) - config.SELECTION_F1_TOLERANCE

    rows: list[dict[str, Any]] = []
    for (reg_covar, kappa), base_frame in fitted_cache.items():
        p_arr = base_frame["p_stress"].to_numpy(dtype="float64")
        for t_on, t_off in threshold_pairs:
            cand_frame = base_frame.copy()
            cand_frame["regime_pred"] = apply_hysteresis(
                p_arr,
                threshold_on=t_on,
                threshold_off=t_off,
            )
            val_slice = cand_frame.reindex(val_index)
            if val_slice.isna().any().any():
                raise ValueError("Validation slice contains NaN values during selection.")

            metrics = _eval_frame_metrics(val_slice)
            obj_j = _selection_objective(metrics)
            kupiec_p = float(metrics["kupiec_p_value"] or 0.0)
            f1_val = float(metrics["regime_f1_stress"] or 0.0)
            feasible = bool(
                kupiec_p >= config.SELECTION_MIN_KUPIEC_P and f1_val >= f1_floor
            )
            cfg = {
                "reg_covar": float(reg_covar),
                "trans_pseudocount": float(kappa),
                "threshold_on": float(t_on),
                "threshold_off": float(t_off),
            }
            rows.append(
                {
                    "config": cfg,
                    "val_metrics": metrics,
                    "objective_j": float(obj_j),
                    "feasible": feasible,
                    "is_v1": bool(cfg == v1_cfg),
                }
            )

    feasible_rows = [r for r in rows if r["feasible"]]
    infeasible_rows = [r for r in rows if not r["feasible"]]
    feasible_rows.sort(key=_candidate_rank_key)
    infeasible_rows.sort(key=_candidate_rank_key)
    ordered_rows = feasible_rows + infeasible_rows

    if feasible_rows:
        selected = dict(feasible_rows[0]["config"])
    else:
        selected = dict(v1_cfg)
    return selected, ordered_rows


def _decide_keep_or_rollback(
    v1_cfg: dict[str, Any],
    selected_cfg: dict[str, Any],
    v1_test: dict[str, float | None],
    v2_test: dict[str, float | None],
) -> dict[str, Any]:
    """Apply the pre-registered keep/rollback guard on the test split."""
    if selected_cfg == v1_cfg:
        return {
            "keep_v2": False,
            "verdict": "v2 identical to v1 (no change)",
            "reasons": [
                "Validation selection chose the exact HMM v1 default configuration."
            ],
        }

    kp_v2 = float(v2_test["kupiec_p_value"] or 0.0)
    f1_v1 = float(v1_test["regime_f1_stress"] or 0.0)
    f1_v2 = float(v2_test["regime_f1_stress"] or 0.0)
    lag_v1 = v1_test["mean_detection_lag_days"]
    lag_v2 = v2_test["mean_detection_lag_days"]
    sw_v1 = float(v1_test["switch_rate_pred"] or 0.0)
    sw_v2 = float(v2_test["switch_rate_pred"] or 0.0)

    kupiec_ok = kp_v2 >= config.SELECTION_MIN_KUPIEC_P
    f1_ok = f1_v2 >= (f1_v1 - config.KEEP_F1_TOLERANCE)
    lag_ok = (lag_v2 is not None) and (lag_v1 is None or lag_v2 <= lag_v1)
    switch_ok = sw_v2 <= sw_v1
    tradeoff_ok = lag_ok or switch_ok

    reasons = [
        (
            f"Kupiec p-value guard (>= {config.SELECTION_MIN_KUPIEC_P:.2f}): "
            f"{kp_v2:.4f} -> {'PASS' if kupiec_ok else 'FAIL'}."
        ),
        (
            f"Stress F1 guard (>= v1 - {config.KEEP_F1_TOLERANCE:.2f} = "
            f"{f1_v1 - config.KEEP_F1_TOLERANCE:.4f}): {f1_v2:.4f} -> "
            f"{'PASS' if f1_ok else 'FAIL'}."
        ),
        (
            f"Lag/turnover improvement (lag <= v1 OR switch_rate <= v1): "
            f"lag {_format_metric(lag_v2, '.2f')} vs {_format_metric(lag_v1, '.2f')} "
            f"({'PASS' if lag_ok else 'FAIL'}), switch_rate {sw_v2:.4f} vs {sw_v1:.4f} "
            f"({'PASS' if switch_ok else 'FAIL'})."
        ),
    ]

    keep = bool(kupiec_ok and f1_ok and tradeoff_ok)
    verdict = "KEEP: adopt HMM v2" if keep else "ROLLBACK: keep HMM v1 as primary"
    return {"keep_v2": keep, "verdict": verdict, "reasons": reasons}


def run_ablation(
    prices: pd.DataFrame | None = None,
    include_audit: bool = True,
) -> dict[str, Any]:
    """Run the full Baseline vs. HMM v1 vs. HMM v2 ablation experiment.

    Args:
        prices: Optional preloaded long-format price DataFrame.
        include_audit: If ``True``, include the 5-seed stability audit across
            both initialization strategies.

    Returns:
        JSON-serializable ablation report dictionary.
    """
    df = prices if prices is not None else load_prices()
    baseline = run_baseline(df)
    base_splits = time_split(baseline.frame)

    val_index = pd.DatetimeIndex(base_splits.val.index)
    test_index = pd.DatetimeIndex(base_splits.test.index)
    assert len(val_index) > 0 and len(test_index) > 0

    v1_cfg = _v1_config()
    selected_cfg, all_candidates = run_selection(df, val_index=val_index)

    v1_res = fit_regime_detector(df, seed=config.SEED)
    v2_res = fit_regime_detector(
        df,
        seed=config.SEED,
        reg_covar=selected_cfg["reg_covar"],
        trans_pseudocount=selected_cfg["trans_pseudocount"],
        init_strategy="quantile",
        threshold_on=selected_cfg["threshold_on"],
        threshold_off=selected_cfg["threshold_off"],
    )

    base_test_frame = baseline.frame.reindex(test_index)
    v1_test_frame = v1_res.frame.reindex(test_index)
    v2_test_frame = v2_res.frame.reindex(test_index)
    for name, frm in (
        ("baseline", base_test_frame),
        ("hmm_v1", v1_test_frame),
        ("hmm_v2", v2_test_frame),
    ):
        assert frm.index.equals(test_index), f"Test index mismatch for {name}."
        if frm.isna().any().any():
            raise ValueError(f"NaN values detected in {name} test frame.")

    base_test_metrics = _eval_frame_metrics(base_test_frame)
    v1_test_metrics = _eval_frame_metrics(v1_test_frame)
    v2_test_metrics = _eval_frame_metrics(v2_test_frame)

    v1_val_row = next(r for r in all_candidates if r["is_v1"])
    v2_val_row = next(r for r in all_candidates if r["config"] == selected_cfg)
    decision = _decide_keep_or_rollback(
        v1_cfg=v1_cfg,
        selected_cfg=selected_cfg,
        v1_test=v1_test_metrics,
        v2_test=v2_test_metrics,
    )

    seed_audit = run_seed_audit(df) if include_audit else None
    val_onsets = int(v1_val_row["val_metrics"]["stress_onsets"] or 0)

    report: dict[str, Any] = {
        "project": "Portfolio Regime Explainer",
        "split": "test",
        "period": {
            "start": test_index.min().strftime("%Y-%m-%d"),
            "end": test_index.max().strftime("%Y-%m-%d"),
        },
        "validation_period": {
            "start": val_index.min().strftime("%Y-%m-%d"),
            "end": val_index.max().strftime("%Y-%m-%d"),
            "n_obs": int(len(val_index)),
        },
        "embargo_days": config.EMBARGO_DAYS,
        "seed": config.SEED,
        "v1_config": v1_cfg,
        "selected_config": selected_cfg,
        "selection_rule": (
            f"Feasible iff kupiec_p_value_val >= {config.SELECTION_MIN_KUPIEC_P:.2f} "
            f"AND f1_val >= f1_val(v1) - {config.SELECTION_F1_TOLERANCE:.2f}. "
            f"Maximize J = f1_stress - {config.SELECTION_LAG_WEIGHT:.2f}*lag - "
            f"{config.SELECTION_SWITCH_WEIGHT:.1f}*max(0, switch_rate_pred - switch_rate_true) "
            f"(missing lag = {config.SELECTION_MISSING_LAG_PENALTY:.1f})."
        ),
        "n_candidates": len(all_candidates),
        "n_feasible": sum(1 for r in all_candidates if r["feasible"]),
        "validation": {
            "hmm_v1": v1_val_row["val_metrics"],
            "hmm_v2": v2_val_row["val_metrics"],
            "v1_row": v1_val_row,
            "top_candidates": all_candidates[:10],
        },
        "test": {
            "baseline": base_test_metrics,
            "hmm_v1": v1_test_metrics,
            "hmm_v2": v2_test_metrics,
        },
        "hmm_v2_fit": {
            "log_likelihood": float(v2_res.params.log_likelihood),
            "n_iter": int(v2_res.params.n_iter),
            "converged": bool(v2_res.params.converged),
            "permutation": list(v2_res.permutation),
            "train_label_agreement_diagnostic": float(v2_res.train_label_agreement),
            "calm_portfolio_vol": float(v2_res.calm_portfolio_vol),
            "stress_portfolio_vol": float(v2_res.stress_portfolio_vol),
        },
        "decision": decision,
        "seed_audit": seed_audit,
        "caveats": [
            (
                f"**Few validation stress onsets:** The 2021 embargoed validation window "
                f"contains only `{val_onsets}` true stress onset(s), so detection-lag "
                "metrics are noisy and sensitive to single episodes."
            ),
            (
                f"**Multiple-comparison risk:** Selection searches `{len(all_candidates)}` "
                "grid configurations (9 model fits x 13 threshold pairs) on one validation "
                "year; apparent validation gains can reflect overfitting."
            ),
            (
                "**Test split used only as a guard:** No parameters or thresholds were "
                "fitted on 2022. Both HMM v1 and HMM v2 remain frozen from the 2019–2020 "
                "training fit (no train+val refit) to keep the comparison fair to v1."
            ),
            (
                "**Synthetic data & correct specification:** Data follow a known 2-state "
                "conditionally Gaussian Markov chain (`K = 2`). A Gaussian HMM is correctly "
                "specified for this generator, so real-market fat tails, jumps, and "
                "structural breaks are likely harder. No real-data out-of-time check has "
                "been run yet."
            ),
            (
                "**Single split & educational scope:** Results show calibration and "
                "regime-diagnostic trade-offs on synthetic data only—not return promises, "
                "trading signals, or personalized investment advice."
            ),
        ],
        "disclaimer": config.DISCLAIMER_SHORT,
    }
    return report


def render_ablation_markdown(report: dict[str, Any]) -> str:
    """Render the Baseline vs. HMM v1 vs. HMM v2 ablation report as Markdown."""
    base = report["test"]["baseline"]
    v1 = report["test"]["hmm_v1"]
    v2 = report["test"]["hmm_v2"]
    cfg = report["selected_config"]
    decision = report["decision"]

    rows: list[tuple[str, str]] = [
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

    lines = [
        "# HMM Optimization & Ablation Report",
        "",
        f"> **Disclaimer:** {report['disclaimer']}",
        "",
        f"- **Test period:** `{report['period']['start']}` to `{report['period']['end']}` (`n_obs = {int(base['n_obs'])}`)",
        f"- **Validation period (selection only):** `{report['validation_period']['start']}` to `{report['validation_period']['end']}` (`n_obs = {report['validation_period']['n_obs']}`)",
        f"- **Embargo days:** `{report['embargo_days']}` | **Seed:** `{report['seed']}`",
        f"- **Selection rule:** {report['selection_rule']}",
        (
            f"- **Selected HMM v2 config:** `reg_covar={cfg['reg_covar']}`, "
            f"`trans_pseudocount={cfg['trans_pseudocount']}`, "
            f"`threshold_on={cfg['threshold_on']}`, "
            f"`threshold_off={cfg['threshold_off']}` "
            f"(`{report['n_feasible']}/{report['n_candidates']}` feasible)"
        ),
        "",
        "## Test-Split Ablation Table",
        "",
        "| Metric | Baseline | HMM v1 | HMM v2 |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for key, fmt in rows:
        lines.append(
            f"| `{key}` | `{_format_metric(base.get(key), fmt)}` | "
            f"`{_format_metric(v1.get(key), fmt)}` | "
            f"`{_format_metric(v2.get(key), fmt)}` |"
        )

    lines.extend(
        [
            "",
            "## Top Validation Candidates",
            "",
            "| Rank | reg_covar | kappa | tau_on | tau_off | Feasible | J | val_F1 | val_lag | val_switch_rate | val_kupiec_p |",
            "| ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rank, row in enumerate(report["validation"]["top_candidates"], start=1):
        rc = row["config"]
        vm = row["val_metrics"]
        tag = " (v1)" if row["is_v1"] else ""
        lines.append(
            f"| {rank}{tag} | `{rc['reg_covar']}` | `{rc['trans_pseudocount']:.0f}` | "
            f"`{rc['threshold_on']:.1f}` | `{rc['threshold_off']:.1f}` | "
            f"`{row['feasible']}` | `{row['objective_j']:.4f}` | "
            f"`{_format_metric(vm['regime_f1_stress'], '.4f')}` | "
            f"`{_format_metric(vm['mean_detection_lag_days'], '.2f')}` | "
            f"`{_format_metric(vm['switch_rate_pred'], '.4f')}` | "
            f"`{_format_metric(vm['kupiec_p_value'], '.4f')}` |"
        )

    if report.get("seed_audit") is not None:
        lines.extend(["", "## Multi-Seed EM Stability Audit (Training Split Only)"])
        for strategy, payload in report["seed_audit"]["strategies"].items():
            s = payload["summary"]
            lines.extend(
                [
                    "",
                    f"### Strategy: `{strategy}`",
                    "",
                    "| Seed | Log-Likelihood | Iter | Conv | Perm | Calm Vol | Stress Vol | Train Agree | Consist vs 42 |",
                    "| ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for run in payload["runs"]:
                lines.append(
                    f"| `{run['seed']}` | `{run['log_likelihood']:.2f}` | "
                    f"`{run['n_iter']}` | `{run['converged']}` | "
                    f"`{run['permutation']}` | `{run['calm_vol']:.6f}` | "
                    f"`{run['stress_vol']:.6f}` | `{run['train_label_agreement']:.4f}` | "
                    f"`{run['label_consistency_vs_seed42']:.4f}` |"
                )
            lines.extend(
                [
                    "",
                    f"- **LL range:** `{s['ll_range']:.4f}` (min `{s['ll_min']:.2f}`, max `{s['ll_max']:.2f}`, std `{s['ll_std']:.4f}`)",
                    f"- **Min label consistency vs seed {payload['reference_seed']}:** `{s['min_label_consistency']:.4f}`",
                    f"- **Max |mean diff| vs seed {payload['reference_seed']}:** `{s['max_abs_mean_diff']:.6f}`",
                    f"- **Std calm / stress vol:** `{s['std_calm_vol']:.6f}` / `{s['std_stress_vol']:.6f}`",
                    f"- **Std transmat diag:** `{[round(v, 6) for v in s['std_transmat_diag']]}`",
                    f"- **All stress_vol > calm_vol:** `{s['all_stress_vol_gt_calm']}`",
                ]
            )

    lines.extend(
        [
            "",
            "## Keep / Rollback Decision",
            "",
            f"- **Verdict:** **{decision['verdict']}** (`keep_v2 = {decision['keep_v2']}`)",
        ]
    )
    for reason in decision["reasons"]:
        lines.append(f"- {reason}")

    lines.extend(
        [
            "",
            "## Limitations, Failure Modes & Stress Caveats",
            "",
        ]
    )
    for caveat in report["caveats"]:
        lines.append(f"- {caveat}")
    lines.append("")
    return "\n".join(lines)


def export_ablation(
    report: dict[str, Any],
    out_dir: Path | str,
    stem: str = "ablation_report",
) -> tuple[Path, Path]:
    """Export the ablation report as deterministic JSON and Markdown files.

    Args:
        report: Ablation report dictionary produced by :func:`run_ablation`.
        out_dir: Destination directory (created if missing).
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
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8", newline="\n")
    return json_path, md_path
