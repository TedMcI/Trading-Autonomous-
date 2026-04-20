from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass(slots=True)
class SystemConfig:
    input_dir: Path
    output_dir: Path
    rebalance_frequency: str = "M"
    fundamental_lag_days: int = 45
    min_fundamental_lag_days: int = 30
    max_fundamental_lag_days: int = 90
    max_fundamental_age_days: int = 400
    max_estimate_age_days: int = 120
    alignment_debug: bool = False
    alignment_debug_ticker_count: int = 3
    earnings_pre_entry_buffer_days: int = 10
    earnings_reduce_buffer_days: int = 5
    earnings_post_drift_window_days: int = 20
    min_price: float = 5.0
    min_median_dollar_volume: float = 5_000_000.0
    transaction_cost_bps: float = 20.0
    max_slippage_bps: float = 35.0
    walk_forward_warmup_months: int = 36
    factor_decay_window: int = 12
    max_names: int = 40
    short_names: int = 20
    max_sector_weight: float = 0.25
    turnover_buffer: float = 0.10
    min_entry_score: float = 0.15
    long_entry_percentile: float = 0.20
    short_entry_percentile: float = 0.20
    long_exit_percentile: float = 0.35
    short_exit_percentile: float = 0.35
    momentum_reversal_threshold: float = -0.05
    max_position_drawdown: float = 0.12
    max_holding_periods: int = 9
    execution_delay_periods: int = 1
    stale_data_penalty_scale: float = 0.20
    rolling_weight_window: int = 12
    min_weight_multiplier: float = 0.75
    max_weight_multiplier: float = 1.25
    regime_smoothing_periods: int = 3
    min_factor_coverage: float = 0.20
    min_capital_deployed: float = 0.50
    drawdown_exposure_floor: float = 0.35
    recent_performance_window: int = 3
    recent_performance_floor: float = -0.02
    drawdown_scaling_threshold: float = 0.08
    kill_switch_drawdown: float = 0.18
    kill_switch_underperformance_months: int = 4
    kill_switch_hit_rate_floor: float = 0.30
    winsor_clip: float = 0.03
    correlation_cutoff: float = 0.85
    market_proxy_ticker: str = "SPY"
    required_files: Dict[str, str] = field(
        default_factory=lambda: {
            "fundamentals": "fundamentals",
            "estimates": "estimates",
            "prices": "prices",
            "membership": "membership",
            "classification": "classification",
        }
    )
    optional_files: Dict[str, str] = field(
        default_factory=lambda: {
            "earnings": "earnings",
        }
    )
    column_aliases: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "company_id": ["company_id", "companyid", "capitaliqcompanyid", "iq_company_id"],
            "ticker": ["ticker", "symbol"],
            "as_of_date": ["as_of_date", "data_date", "period_date"],
            "fiscal_period_end": ["fiscal_period_end", "fiscalperiodend", "period_end_date"],
            "filing_date": ["filing_date", "filingdate", "publication_date", "report_date"],
            "report_date": ["report_date", "reportdate"],
            "snapshot_date": ["snapshot_date", "estimate_date", "revision_date", "as_of_date"],
            "estimate_date": ["estimate_date", "estimatedate"],
            "member_from": ["member_from", "start_date", "entry_date"],
            "member_to": ["member_to", "end_date", "exit_date"],
            "date": ["date", "price_date", "trading_date"],
            "adj_close": ["adj_close", "adjusted_close", "price_close_adjusted", "close"],
            "close": ["close", "price_close"],
            "volume": ["volume", "trading_volume"],
            "sector": ["sector", "gics_sector", "sector_name"],
            "industry": ["industry", "gics_industry", "industry_name"],
            "subindustry": ["subindustry", "gics_subindustry"],
            "earnings_date": ["earnings_date", "earningsannouncementdate", "announcement_date", "earnings_release_date"],
            "eps_surprise_pct": ["eps_surprise_pct", "epssurprisepct", "earnings_surprise_pct", "eps_surprise_percent"],
            "estimate_dispersion": ["estimate_dispersion", "eps_dispersion", "eps_stddev", "consensus_dispersion"],
            "sales_ttm": ["sales_ttm", "revenue", "sales"],
            "ebitda_ttm": ["ebitda_ttm", "ebitda"],
            "net_income_ttm": ["net_income_ttm", "net_income", "netincome"],
            "eps_ntm": ["eps_ntm", "eps_estimate", "eps_consensus"],
            "sales_ntm": ["sales_ntm", "revenue_estimate", "sales_estimate"],
        }
    )
