# Capital IQ Point-in-Time Trading Intelligence System

This repository contains a production-minded research and signal-generation pipeline built for messy S&P Capital IQ Pro exports. It prioritizes point-in-time correctness, robustness to export issues, and stable factor construction over complexity.

## Failure Mode Controls

1. **Lookahead bias**: every dataset is converted to an `effective_date`; fundamentals use `filing_date + lag`, estimates use snapshot/update dates, and only data known by rebalance date is used.
2. **Survivorship bias**: the universe comes from dated membership history, not today’s S&P 500 list.
3. **Estimate leakage**: revisions and forward metrics require snapshot dates and are only used after publication.
4. **Overfitting**: the system uses only four factor families with equal-weight default scoring.
5. **Multicollinearity**: family correlations are measured and highly redundant families are dropped.
6. **Messy exports**: schema validation, column aliasing, duplicate removal, and logging catch common export errors.
7. **Date alignment mistakes**: price, fundamentals, estimates, and membership use separate point-in-time alignment rules.
8. **Stale data**: stale fundamentals/estimates are age-filtered before feature construction.
9. **Transaction costs**: turnover is measured from actual rebalances and one-way costs are applied to trading.
10. **Regime changes**: performance is segmented by simple market regimes and factor decay can be monitored.
11. **Liquidity constraints**: low-price and low-dollar-volume names are excluded before ranking.
12. **Extreme outliers**: features are winsorized and then standardized cross-sectionally.

## Capital IQ Export Design

Use only high-signal datasets:

- **Core Fundamentals**: `company_id`, `ticker`, `as_of_date`, `fiscal_period_end`, `filing_date`, `sector`, `industry`, `market_cap`, `enterprise_value`, `sales_ttm`, `ebitda_ttm`, `net_income_ttm`, `free_cash_flow_ttm`, `book_value`, `total_assets`, `total_debt`, `cash_and_equivalents`, `current_ratio`, `gross_margin`, `operating_margin`, `roic`, `roe`, `asset_turnover`, `accruals`
  - Why: enough for value and quality without ten redundant versions of valuation metrics.
- **Estimates & Revisions**: `company_id`, `ticker`, `snapshot_date`, `fiscal_year`, `eps_ntm`, `sales_ntm`, `ebitda_ntm`, `eps_revision_30d`, `eps_revision_90d`, `target_price`, `num_estimates`
  - Why: captures changing expectations, which are often stronger than stale reported fundamentals.
- **Price & Volume**: `company_id`, `ticker`, `date`, `close`, `adj_close`, `volume`, `dollar_volume`
  - Why: needed for momentum, liquidity filters, volatility, and realistic implementation.
- **Sector / Industry / Universe**: `company_id`, `ticker`, `member_from`, `member_to`, `index_name`, `sector`, `industry`, `subindustry`
  - Why: avoids survivorship bias and controls concentration.

## Exact Export Instructions

1. Export historical S&P 500 membership with start and end dates.
2. Export daily price history with adjusted close and volume for all historical constituents.
3. Export fundamental history with filing/publication dates.
4. Export analyst estimate snapshots or revision history with snapshot/update dates.
5. Export sector and industry classification keyed by company identifier.

Use CSV when possible, one dataset per file, and keep a stable Capital IQ company ID across all exports.

## Feature Set

- **Value**: `fcf_yield`, `ebitda_ev`, `book_to_market`
- **Quality**: `roic`, `gross_margin`, low `accruals`
- **Momentum**: 12-1 momentum, 6-1 momentum, low volatility penalty
- **Revisions**: 30-day EPS revision, 90-day EPS revision, forward EPS yield

Within each family, features are winsorized, z-scored, and averaged. Final ranking is equal-weight across surviving factor families by default.

## Workflow

1. Export files from Capital IQ Pro into an input folder.
2. Run:

```powershell
python -m ciq_factor_system.cli --input-dir .\data --output-dir .\outputs
```

3. Review:
   - `ranked_signals.csv`
   - `signal_history.csv`
   - `portfolio_targets.csv`
   - `backtest_summary.csv`
   - `factor_diagnostics.csv`
   - `factor_coverage.csv`
   - `model_diagnostics.csv`
   - `adaptive_weight_history.csv`
   - `forward_monitor.csv`
   - `exposure_monitor.csv`
   - `accuracy_monitor.csv`
   - `kill_switch_report.csv`
   - `run.log`

## Notes

- No auto-trading is included.
- If critical point-in-time fields are missing, the system fails loudly rather than silently introducing bias.
- `earnings.csv` is optional in code but should be treated as part of the real production export set if you want earnings-aware entry and exit behavior.
- Regime outputs are smoothed to reduce flip-flopping, and the system now reports low deployment, factor coverage deterioration, and kill-switch states explicitly.
