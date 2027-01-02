<p align="center"><img src="app/assets/logo.svg" width="96" alt="Portfolio Regime Explainer logo"></p>

# Portfolio Regime Explainer

[![CI](https://github.com/haokunli-student/portfolio-regime-explainer/actions/workflows/ci.yml/badge.svg)](https://github.com/haokunli-student/portfolio-regime-explainer/actions/workflows/ci.yml)

**Repository:** https://github.com/haokunli-student/portfolio-regime-explainer *(under [haokunli-student](https://github.com/haokunli-student?tab=repositories); update slug only if the final repo name differs)*

> **Educational disclaimer:** This prototype uses synthetic data for educational
> illustration only. It does **not** provide personalized investment advice,
> makes no buy/sell/hold recommendations, and promises no returns. See
> [`DISCLAIMER.md`](DISCLAIMER.md).

An offline, reproducible educational tool for the *"AI in Finance: Investing &
Financial Decisions"* student hackathon. It evaluates transparent portfolio
risk-forecasting baselines (rolling historical VaR/ES) and market-regime
diagnostics using strict chronological splits, leading embargoes, and
calibration-focused metrics.

## Problem

New investors and finance students often struggle to understand how portfolio
risk shifts between calm and stressed market environments—and why naive,
backward-looking risk estimates fail during sudden drawdowns. This project
provides a clean, reproducible sandbox to inspect risk calibration, regime
classification lag, and modeling assumptions without real-money claims.

## Target Users

- Students, learners, and educators exploring quantitative risk diagnostics.
- Hackathon judges verifying methodology, reproducibility, and limitations.
- **Not intended for** live trading, brokerage execution, or personalized
  portfolio advice.

## Data Sources

The repository bundles a **100% synthetic, deterministic** daily dataset at
[`data/sample/synthetic_prices.csv`](data/sample/synthetic_prices.csv)
(4 synthetic assets × 1,044 business days = 4,176 rows, `2019-01-01` through
`2022-12-30`, fixed seed `42`). No external API keys or downloads are required.

- Schema, Markov regime parameters, and regeneration instructions:
  [`data/README.md`](data/README.md)
- Dataset attribution and future public-data placeholder:
  [`ATTRIBUTION.md`](ATTRIBUTION.md)

## Architecture

```mermaid
flowchart LR
    A["data/generate_sample.py"] --> B["data/sample/synthetic_prices.csv"]
    B --> C["src/data_loader.py\n(validate, check missing, embargoed split)"]
    C --> D["src/baseline.py\n(historical VaR/ES + vol threshold)"]
    C --> M["src/models/regime_detector.py\n(2-state Gaussian HMM, train-only EM)"]
    D --> E["src/eval/metrics.py & compare.py\n(Kupiec POF, pinball, bal. acc., F1, lag)"]
    M --> E
    E --> F["app/main.py\n(Streamlit UI & --cli --compare)"]
    F --> G["reports/\n(JSON & Markdown)"]
```

## AI Method

The repository pairs deterministic statistical baselines with a pure-NumPy,
offline **2-state full-covariance multivariate Gaussian HMM**
([`src/models/regime_detector.py`](src/models/regime_detector.py), no
`hmmlearn` or `scipy` required):

- **Training:** Baum-Welch EM in the log domain (Rabiner, 1989) with `3`
  deterministic/seeded restarts (`PRE_SEED=42`, `max_iter=100`, `tol=1e-4`,
  `reg_covar=1e-6`), fitted **strictly** on the `2019-01-01` to `2020-12-31`
  training split across all `4` asset returns. Parameters are frozen for
  validation and test evaluation.
- **Causal inference (no look-ahead):** Uses one-step-ahead predictive state
  probabilities `P(s_t | x_0..x_{t-1})` propagated from the forward filter.
  Neither Viterbi decoding nor smoothed posteriors are used.
- **Mixture risk forecasts:** Computes one-step-ahead 95% VaR and Expected
  Shortfall analytically from the predictive 2-component Gaussian mixture.
- **Unsupervised label alignment:** Orders states by ascending equal-weight
  portfolio variance (`index 1 = stress`). Post-hoc training label agreement
  (`0.9465`) is reported strictly as a diagnostic and never used for fitting or
  alignment.

## Quickstart

No API keys or paid services are needed. Requires Python 3.11 (compatible with
3.10–3.12).

### Windows (PowerShell)

```powershell
# 1. Create and activate a fresh virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. (Optional) Regenerate the bundled synthetic CSV deterministically
python data/generate_sample.py

# 4. Run smoke tests
pytest -q

# 5. Run headless CLI pipeline and export JSON/Markdown reports
python -m app.main --cli

# 6. Export Baseline vs. Gaussian HMM comparison and ablation reports
python -m app.main --cli --compare

# 7. (Optional) Real-data out-of-time check (offline-safe; skips cleanly if no network)
python -m src.eval.oot_check --fetch
# Or supply a vetted public/GitHub-hosted raw CSV URL or local CSV:
# python -m src.eval.oot_check --url https://raw.githubusercontent.com/<org>/<repo>/main/series.csv
# python -m src.eval.oot_check --csv path\to\series.csv

# 8. Launch the interactive Streamlit dashboard
streamlit run app/main.py
# (Optional) One-command offline demo launcher + 60-90s recording cue sheet:
# .\scripts\demo.ps1 [-PrintOnly] [-SkipTests] [-NoBrowser] [-Port 8502]
```

### macOS / Linux (Bash)

```bash
# 1. Create and activate a fresh virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. (Optional) Regenerate the bundled synthetic CSV deterministically
python data/generate_sample.py

# 4. Run smoke tests
pytest -q

# 5. Run headless CLI pipeline and export JSON/Markdown reports
python -m app.main --cli

# 6. Export Baseline vs. Gaussian HMM comparison and ablation reports
python -m app.main --cli --compare

# 7. (Optional) Real-data out-of-time check (offline-safe; skips cleanly if no network)
python -m src.eval.oot_check --fetch
# Or supply a vetted public/GitHub-hosted raw CSV URL or local CSV:
# python -m src.eval.oot_check --url https://raw.githubusercontent.com/<org>/<repo>/main/series.csv
# python -m src.eval.oot_check --csv path/to/series.csv

# 8. Launch the interactive Streamlit dashboard
streamlit run app/main.py
```

Optional environment variable overrides (`PRE_DATA_PATH`, `PRE_REPORT_DIR`,
`PRE_SEED`) are documented in [`.env.example`](.env.example).

## Evaluation Summary (Baseline)

The reference baselines are evaluated on the embargoed **test split**
(`2022-01-10` to `2022-12-30`; `255` business days after dropping the first `5`
leading business days of 2022 to reduce rolling-window leakage).

- **Baseline A (Risk forecast):** Rolling 60-day historical 95% VaR and ES on
  an equal-weight portfolio, lagged by 1 business day.
- **Baseline B (Regime classifier):** Rolling 20-day volatility threshold
  classifier (`threshold = 0.008369`, fitted strictly on the `2019–2020`
  training split at the 80th percentile), lagged by 1 business day.

Reproduced via `python -m app.main --cli` with `PRE_SEED=42`:

| Metric | Value | Notes |
| :--- | ---: | :--- |
| `n_obs` | `255` | Evaluated business days in test split |
| `var_breach_rate` | `0.0667` | Observed fraction where `return < VaR` |
| `expected_breach_rate` | `0.0500` | Nominal tail rate (`1 - alpha`) |
| `kupiec_lr` | `1.3562` | Kupiec POF likelihood-ratio statistic |
| `kupiec_p_value` | `0.2442` | Chi-square(1) p-value (exact via `math.erfc`) |
| `pinball_loss_q05` | `0.000787` | Left-tail quantile loss (lower is better) |
| `regime_balanced_accuracy` | `0.8774` | Mean recall across calm (`0`) and stress (`1`) |
| `regime_f1_stress` | `0.7273` | F1 score on stress class (`1`) |
| `max_drawdown_descriptive` | `-0.1514` | Descriptive peak-to-trough drawdown only |

**Key assumptions:**

- Synthetic, seeded multi-asset daily returns (overall stress share: `21.74%`;
  `51` stress days in calendar year 2022).
- Equal-weight portfolio rebalanced daily with no drift.
- Rolling 60-day historical VaR/ES window shifted by 1 day (no look-ahead).
- No transaction costs, taxes, slippage, dividends, or liquidity constraints.
- Conditionally Gaussian regime shocks understate real-world fat tails.

### Baseline vs. Gaussian HMM (Test Split)

Both models are evaluated on the exact same embargoed test index
(`2022-01-10` to `2022-12-30`, `n_obs = 255`) via
`python -m app.main --cli --compare` (`PRE_SEED=42`):

| Metric | Baseline | Gaussian HMM |
| :--- | ---: | ---: |
| `n_obs` | `255` | `255` |
| `var_breach_rate` | `0.0667` | `0.0431` |
| `expected_breach_rate` | `0.0500` | `0.0500` |
| `kupiec_lr` | `1.3562` | `0.2646` |
| `kupiec_p_value` | `0.2442` | `0.6070` |
| `pinball_loss_q05` | `0.000787` | `0.000727` |
| `regime_balanced_accuracy` | `0.8774` | `0.8915` |
| `regime_f1_stress` | `0.7273` | `0.8172` |
| `max_drawdown_descriptive` | `-0.1514` | `-0.1514` |
| `true_switches` | `9` | `9` |
| `pred_switches` | `3` | `9` |
| `switch_rate_pred` | `0.0118` | `0.0354` |
| `stress_onsets` | `4` | `4` |
| `onsets_detected` | `3` | `3` |
| `mean_detection_lag_days` | `1.00` | `1.33` |

HMM fit summary (training split only): converged in `6` iterations
(`log_likelihood = 6996.39`), variance-sorted permutation `[1, 0]`, calm
portfolio daily vol `0.005494`, stress portfolio daily vol `0.013115`, and
post-hoc diagnostic `train_label_agreement = 0.9465`.

Probability calibration & transition persistence diagnostics (`comparison_report.md`):
- `brier_p_stress = 0.0553`, `ece_p_stress_5bin = 0.0190` (5-bin Expected Calibration Error on `[0, 1]`).
- `p_stay_calm = 0.9873` (`78.82` days implied mean calm duration), `p_stay_stress = 0.9439` (`17.82` days implied mean stress duration), `stationary_stress_share = 0.1844` (vs. synthetic generator's `0.1667` theoretical stationary share).

## Optimization & Ablation (HMM v2)

Running `python -m app.main --cli --compare` also runs a multi-seed stability
audit and a strict **train-fit / validation-select / test-once** ablation
(exporting gitignored `reports/ablation_report.json` and
`reports/ablation_report.md`):

- **Selection protocol:** `9` frozen training-only HMM fits
  (`reg_covar` in `{1e-6, 1e-5, 1e-4}`, sticky transition pseudo-count
  `kappa` in `{0, 10, 50}`) × `13` causal hysteresis threshold pairs
  `(tau_on, tau_off)` = `117` candidates evaluated strictly on the embargoed
  `2021` validation split (`2021-01-08` to `2021-12-31`, `n_obs = 256`).
  Feasibility requires `kupiec_p_value_val >= 0.05` and
  `f1_val >= f1_val(v1) - 0.01`; objective maximizes
  `J = f1_stress - 0.02 * lag - 1.0 * max(0, switch_rate_pred - switch_rate_true)`.
- **Selected HMM v2 config (`14/117` feasible):**
  `reg_covar=1e-06`, `trans_pseudocount=0.0`, `threshold_on=0.4`,
  `threshold_off=0.4` (no train+val refit, keeping the comparison fair to v1).

| Metric | Baseline | HMM v1 | HMM v2 |
| :--- | ---: | ---: | ---: |
| `var_breach_rate` | `0.0667` | `0.0431` | `0.0431` |
| `expected_breach_rate` | `0.0500` | `0.0500` | `0.0500` |
| `kupiec_lr` | `1.3562` | `0.2646` | `0.2646` |
| `kupiec_p_value` | `0.2442` | `0.6070` | `0.6070` |
| `pinball_loss_q05` | `0.000787` | `0.000727` | `0.000727` |
| `regime_balanced_accuracy` | `0.8774` | `0.8915` | `0.8843` |
| `regime_f1_stress` | `0.7273` | `0.8172` | `0.7917` |
| `max_drawdown_descriptive` | `-0.1514` | `-0.1514` | `-0.1514` |
| `pred_switches` | `3` | `9` | `11` |
| `switch_rate_pred` | `0.0118` | `0.0354` | `0.0433` |
| `stress_onsets` | `4` | `4` | `4` |
| `onsets_detected` | `3` | `3` | `3` |
| `mean_detection_lag_days` | `1.00` | `1.33` | `1.33` |
| `brier_p_stress` | `n/a` | `0.0553` | `0.0553` |

- **Multi-seed EM stability audit (training split only, seeds `{7, 11, 42, 123, 2027}`):**
  Both `quantile` and `random` initialization strategies converged on all `5`
  seeds with identical summary stability: `LL range = 0.0069` (`6996.39`, std
  `0.0028`), `min label consistency vs seed 42 = 1.0000`,
  `max |mean diff| vs seed 42 = 0.000011`, `std calm / stress vol = 0.000001 / 0.000009`,
  `std transmat diag = [6.2e-05, 0.000196]`, and `all stress_vol > calm_vol = True`.
- **Pre-registered verdict:** **ROLLBACK: keep HMM v1 as primary** (`keep_v2 = False`).
  Although lowering `tau_on/tau_off` to `0.4` improved 2021 validation lag
  (`1.00` vs `1.25`), on the untouched 2022 test guard it failed the stress F1
  guard (`0.7917 < 0.7972`), increased turnover (`0.0433` vs `0.0354`), and
  did not reduce test lag (`1.33` vs `1.33`). Default settings stay on HMM v1.

## Limitations, Failure Modes & Stress Caveats

- **VaR breach rate vs. nominal 5%:** On `n_obs = 255` days (expected `12.75`
  breaches), the baseline recorded `17` breaches (`0.0667`, Kupiec
  `p = 0.2442`, does not reject at 5%) and the HMM recorded `11` breaches
  (`0.0431`, Kupiec `p = 0.6070`, does not reject at 5%). Even when Kupiec POF
  does not reject at 5%, the test has limited statistical power over ~255
  business days; observed under-coverage means tail risk was understated during
  stress rather than providing any return guarantee or protective claim.
- **Regime-switching lag & missed onsets:** Both detectors use `t - 1`
  information only (no Viterbi or smoothed posteriors), so they react after a
  stress episode begins. Baseline detected `3/4` stress onsets (missed `1`,
  mean lag `1.00` days); HMM detected `3/4` onsets (missed `1`, mean lag
  `1.33` days), with higher switching turnover (`9` vs. `3` predicted
  switches).
- **Label-alignment ambiguity:** HMM states are ordered unsupervisedly by
  ascending portfolio variance (`index 1 = stress`). If two states have similar
  volatilities or when `K > 2`, variance ordering can become ambiguous and flip
  labels across seeds. Post-hoc training label agreement (`0.9465`) is reported
  strictly as a diagnostic and is never used for fitting or alignment.
- **Synthetic-data & specification bias:** Data are drawn from a known 2-state
  conditionally Gaussian Markov chain (`K = 2`). Because the Gaussian HMM is
  correctly specified for this synthetic generator, its metrics may appear more
  favorable than on real markets with fat tails, jumps, skewness, gradual
  transitions, liquidity dry-ups, and structural breaks. No real-data
  out-of-time check has been run yet.
- **Single seed & single split:** All results come from one fixed seed
  (`PRE_SEED=42`) and one chronological test split without bootstrap confidence
  intervals or multi-seed variance bands.
- **What users should verify:** Follow the 8-item verification checklist in
  [`DISCLAIMER.md`](DISCLAIMER.md) before adapting or interpreting any output.

## Disclaimer

This repository is strictly an educational student project. Read the full
non-advisory notice and verification checklist in
[`DISCLAIMER.md`](DISCLAIMER.md).

## Attribution

Datasets, libraries, contributor placeholders, and AI-assistance disclosures are
documented in [`ATTRIBUTION.md`](ATTRIBUTION.md).

## License

Licensed under the [MIT License](LICENSE) (Copyright (c) 2026 Haokun LI).
