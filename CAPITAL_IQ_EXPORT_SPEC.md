# Capital IQ Pro Export Specification

This system is intentionally selective. Export only the fields below.

## Core Fundamentals

| Field | Why included | Problem solved |
|---|---|---|
| `company_id` | Stable security/company key across files | Prevents bad joins from ticker changes |
| `ticker` | Human-readable identifier for outputs | Makes rankings and logs operationally useful |
| `as_of_date` | Original accounting observation date | Preserves source timing context |
| `fiscal_period_end` | Reporting period reference | Separates economic period from availability date |
| `filing_date` | First date the market could observe the data | Prevents lookahead bias |
| `sector` | Sector-relative risk control | Prevents hidden concentration |
| `industry` | Peer context for interpretation | Avoids cross-industry apples-to-oranges comparisons |
| `market_cap` | Equity valuation denominator | Needed for book-to-market and size awareness |
| `enterprise_value` | Cleaner valuation denominator than market cap alone | Supports capital-structure-neutral value signals |
| `sales_ttm` | Scale and optional validation metric | Supports sanity checks on valuation relationships |
| `ebitda_ttm` | Operating cash-earnings proxy | Supports robust value signal via `EBITDA/EV` |
| `net_income_ttm` | Profitability reference | Helps coverage checks and future extensions |
| `free_cash_flow_ttm` | High-signal cash valuation input | Supports `FCF/EV`, often stronger than P/E |
| `book_value` | Asset-based valuation anchor | Supports book-to-market |
| `total_assets` | Balance-sheet scale | Useful for accrual and quality checks |
| `total_debt` | Leverage context | Helps avoid misleading equity-only valuation views |
| `cash_and_equivalents` | Balance-sheet quality context | Useful for EV validation and distress checks |
| `current_ratio` | Basic balance-sheet health | Helps identify fragile firms |
| `gross_margin` | Business quality and pricing power | Supports quality factor |
| `operating_margin` | Operating discipline check | Helps distinguish durable profitability |
| `roic` | Capital efficiency | Core quality metric |
| `roe` | Supplementary profitability signal | Additional quality context, especially when ROIC missing |
| `asset_turnover` | Efficiency measure | Helps separate margin from efficiency quality |
| `accruals` | Earnings quality proxy | Penalizes low-quality accounting earnings |

## Estimates & Revisions

| Field | Why included | Problem solved |
|---|---|---|
| `company_id` | Stable join key | Prevents mismatch across snapshots |
| `ticker` | Readable identifier | Supports analyst review |
| `snapshot_date` | Date estimate became observable | Prevents estimate leakage |
| `fiscal_year` | Forecast horizon identifier | Prevents mixing different forward periods |
| `eps_ntm` | Forward earnings expectation | Supports forward yield and earnings power |
| `sales_ntm` | Forward demand expectation | Cross-checks EPS revisions driven by non-operational items |
| `ebitda_ntm` | Forward operating expectation | Useful forward profitability anchor |
| `eps_revision_30d` | Short-horizon analyst change | Captures recent information flow |
| `eps_revision_90d` | Medium-horizon analyst change | Adds persistence to revision signal |
| `target_price` | Optional sentiment/context field | Useful for diagnostics, not core ranking |
| `num_estimates` | Breadth/coverage measure | Helps downweight thin analyst coverage |
| `estimate_dispersion` | Cross-analyst disagreement measure | Adds a differentiated signal less crowded than straight consensus revisions |

## Earnings Calendar

| Field | Why included | Problem solved |
|---|---|---|
| `earnings_date` | Next known announcement date | Prevents opening positions into binary event risk by accident |
| `eps_surprise_pct` | Magnitude and direction of earnings surprise | Supports post-earnings drift logic and event diagnostics |

## Price & Volume

| Field | Why included | Problem solved |
|---|---|---|
| `company_id` | Stable join key | Keeps history aligned despite ticker changes |
| `ticker` | Human-readable identifier | Makes output tradable |
| `date` | Trading date | Core timeline for momentum and backtesting |
| `close` | Raw reference price | Backup if adjusted price missing |
| `adj_close` | Split/dividend-adjusted price | Prevents false momentum signals |
| `volume` | Trading activity | Supports liquidity controls |
| `dollar_volume` | Direct implementation measure | Avoids unrealistic inclusion of illiquid names |

## Sector / Industry / Universe

| Field | Why included | Problem solved |
|---|---|---|
| `member_from` | Date a stock entered the index | Avoids survivorship bias |
| `member_to` | Date a stock left the index | Avoids survivorship bias |
| `index_name` | Universe identifier | Prevents mixing wrong benchmark universe |
| `subindustry` | Finer peer grouping | Improves interpretation and optional neutralization |

## Export Rules

1. Use dated history, not “latest available” static pulls.
2. Keep one dataset per file.
3. Prefer CSV.
4. Do not rename files arbitrarily; include `fundamentals`, `estimates`, `prices`, `membership`, and `classification` in filenames.
5. If Capital IQ offers both announcement date and filing date, include the earliest market-observable date available and map it to `filing_date`.
