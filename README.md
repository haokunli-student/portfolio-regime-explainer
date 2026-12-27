# Portfolio Regime Explainer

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
    D --> E["src/eval/metrics.py\n(Kupiec POF, pinball, bal. acc., F1)"]
    E --> F["app/main.py\n(Streamlit UI & --cli exporter)"]
    F --> G["reports/\n(JSON & Markdown)"]
```

## AI Method (Planned)

- **Day 1–2 (current):** Deterministic statistical reference baselines only
  (no trained ML/AI weights).
- **TODO (Day 3+):** Add a probabilistic AI/ML regime detector (e.g., Gaussian
  Hidden Markov Model or Gaussian Mixture Model) fitted strictly on the
  training window (`2019-01-01` to `2020-12-31`), and compare it head-to-head
  against the volatility-threshold baseline on the exact same embargoed
  validation and test splits.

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

# 6. Launch the interactive Streamlit dashboard
streamlit run app/main.py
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

# 6. Launch the interactive Streamlit dashboard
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

## Limitations & Risks

- **Synthetic data is not real markets:** Gaussian regime-switching returns
  omit real-world fat tails, skewness, volatility clustering within a regime,
  corporate actions, liquidity dry-ups, and structural macro breaks.
- **Regime detection lag:** Backward-looking 20-day rolling volatility reacts
  *after* a stress regime begins and can stay elevated after stress subsides.
- **VaR blind spots:** Historical 95% VaR describes the frequency of mild tail
  exceedances in a short window; it does not bound extreme crisis losses.
- **No causal or forward claims:** Metrics measure calibration and detection on
  synthetic data—never expected investment returns.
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

Licensed under the MIT License placeholder in [`LICENSE`](LICENSE) (`TODO:`
confirm license and fill in `YOUR NAME`).
