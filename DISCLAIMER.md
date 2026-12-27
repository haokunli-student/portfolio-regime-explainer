# Disclaimer & Limitations

## Educational Scope

**Portfolio Regime Explainer** is an educational student project created for the
*"AI in Finance: Investing & Financial Decisions"* hackathon. It demonstrates
how risk-estimation baselines (rolling historical Value-at-Risk and Expected
Shortfall) and market-regime diagnostics can be evaluated transparently with
chronological splits and calibration metrics.

All bundled results are computed on **synthetic, deterministically generated
price series** rather than live or real-world market data.

## Non-Advisory Notice

- This software does **not** provide personalized investment, financial, legal,
  or tax advice.
- Nothing produced by this repository (charts, tables, metrics, regime labels,
  or exported reports) constitutes a buy, sell, hold, or allocation
  recommendation for any security or asset class.
- This project makes **no guarantees of future returns**, loss limits, or
  downside protection.
- Past performance—and especially simulated/synthetic performance—is **not**
  indicative of future results.

If you are considering real financial decisions, consult a qualified, licensed
financial professional and verify all data independently.

## User Verification Checklist

Before interpreting or adapting any output from this project, verify the
following:

- [ ] **Data origin:** Confirm whether the input CSV is the bundled synthetic
      dataset (`data/sample/synthetic_prices.csv`) or a real public dataset you
      supplied, and check its licensing and timestamp alignment.
- [ ] **Data quality:** Check that there are no missing business days, stale
      prices, duplicate `(date, asset)` rows, corporate-action errors, or
      currency mismatches.
- [ ] **Split & leakage checks:** Verify that train/validation/test cutoffs
      are strictly chronological and that the embargo window matches or exceeds
      your longest rolling feature lookback if you add new features.
- [ ] **Model assumptions:** Confirm that equal-weight assumptions, zero
      transaction costs, normal regime shocks, and constant transition
      probabilities are acceptable for your educational question.
- [ ] **Risk-metric limits:** Remember that historical VaR/ES at 95% does not
      capture tail events beyond the sample, liquidity dry-ups, or structural
      breaks.
- [ ] **Regime detection lag:** Check that backward-looking rolling volatility
      reacts after a stress regime begins and may misclassify short spikes or
      calm-down transitions.
- [ ] **Independent confirmation:** Re-run `pytest` and `python -m app.main --cli`
      in a clean virtual environment to reproduce every reported number before
      citing them.
- [ ] **Real-world suitability:** Do not connect this educational prototype to
      brokerage accounts or real capital without independent validation,
      compliance review, and professional guidance.
