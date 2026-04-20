from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SystemConfig
from .monitoring import (
    apply_capital_allocation_controls,
    build_exposure_monitor,
    build_kill_switch_report,
    compute_accuracy_monitor,
)
from .regime import classify_market_regime
from .utils import annualized_sharpe, max_drawdown


@dataclass(slots=True)
class BacktestArtifacts:
    returns: pd.DataFrame
    summary: pd.DataFrame
    regime_summary: pd.DataFrame
    decay_summary: pd.DataFrame
    forward_monitor: pd.DataFrame
    exposure_monitor: pd.DataFrame
    accuracy_monitor: pd.DataFrame
    kill_switch_report: pd.DataFrame


def run_backtest(portfolio: pd.DataFrame, price_panel: pd.DataFrame, raw_prices: pd.DataFrame, config: SystemConfig) -> BacktestArtifacts:
    if portfolio.empty:
        empty = pd.DataFrame()
        return BacktestArtifacts(empty, empty, empty, empty, empty, empty, empty, empty)

    carry_columns = [column for column in ["company_id", "rebalance_date", "price", "median_dollar_volume_63d", "composite_score"] if column in price_panel.columns]
    future_returns = price_panel[carry_columns].copy()
    future_returns["entry_price"] = future_returns.groupby("company_id")["price"].shift(-config.execution_delay_periods)
    future_returns["exit_price"] = future_returns.groupby("company_id")["price"].shift(-(config.execution_delay_periods + 1))
    future_returns["forward_return"] = future_returns["exit_price"] / future_returns["entry_price"] - 1

    joined = portfolio.merge(
        future_returns[[column for column in ["company_id", "rebalance_date", "forward_return", "median_dollar_volume_63d", "composite_score"] if column in future_returns.columns]],
        on=["company_id", "rebalance_date"],
        how="left",
        suffixes=("", "_model"),
    )
    joined["gross_contribution"] = joined["target_weight"] * joined["forward_return"]
    turnover = joined.groupby("rebalance_date")["turnover"].first().fillna(0.0)
    gross = joined.groupby("rebalance_date")["gross_contribution"].sum().fillna(0.0)
    # Per-date participation rank: size vs ADV measured within each rebalance,
    # not globally, to avoid cross-sectional bias in slippage estimates.
    if "median_dollar_volume_63d" in joined.columns:
        joined["_adv"] = joined["median_dollar_volume_63d"].replace(0, np.nan)
    else:
        joined["_adv"] = 1.0
    joined["_participation"] = (joined["target_weight"].abs() / joined["_adv"]).fillna(0.0)
    joined["_participation_pct"] = joined.groupby("rebalance_date")["_participation"].rank(pct=True)
    joined["estimated_slippage_bps"] = (
        config.transaction_cost_bps + config.max_slippage_bps * joined["_participation_pct"]
    )
    slippage_cost = joined.groupby("rebalance_date").apply(
        lambda frame: (frame["target_weight"].abs() * frame["estimated_slippage_bps"] / 10_000.0).sum()
    )
    cost = turnover * (config.transaction_cost_bps / 10_000.0) * 2 + slippage_cost.reindex(gross.index).fillna(0.0)
    net = gross - cost

    returns = pd.DataFrame(
        {
            "rebalance_date": gross.index,
            "gross_return": gross.values,
            "turnover": turnover.reindex(gross.index).values,
            "transaction_cost": cost.reindex(gross.index).values,
            "net_return": net.reindex(gross.index).values,
        }
    )
    returns["equity_curve"] = (1 + returns["net_return"].fillna(0.0)).cumprod()
    returns["sample"] = "test"
    warmup = min(config.walk_forward_warmup_months, max(len(returns) // 2, 1))
    if len(returns) > warmup:
        returns.loc[returns.index[:warmup], "sample"] = "train"
    returns = apply_capital_allocation_controls(returns, config)

    summary_rows = []
    for sample_name, sample_df in [("full", returns)] + list(returns.groupby("sample")):
        months = max(len(sample_df), 1)
        local_equity = (1 + sample_df["scaled_net_return"].fillna(0.0)).cumprod()
        cagr = float(local_equity.iloc[-1] ** (12 / months) - 1) if not sample_df.empty else 0.0
        summary_rows.append(
            {
                "sample": sample_name,
                "cagr": cagr,
                "sharpe": annualized_sharpe(sample_df["scaled_net_return"]),
                "max_drawdown": max_drawdown(local_equity),
                "avg_turnover": sample_df["turnover"].mean(),
                "avg_monthly_return": sample_df["scaled_net_return"].mean(),
                "hit_rate": (sample_df["scaled_net_return"] > 0).mean(),
                "avg_exposure_scale": sample_df["exposure_scale"].mean(),
                "months": months,
            }
        )
    summary = pd.DataFrame(summary_rows)

    regimes = classify_market_regime(raw_prices, config.market_proxy_ticker, config.rebalance_frequency, config.regime_smoothing_periods)
    regime_summary = returns.merge(regimes, on="rebalance_date", how="left")
    regime_summary = regime_summary.groupby("regime", dropna=False)["scaled_net_return"].agg(["mean", "std", "count"]).reset_index()
    decay_summary = build_factor_decay(price_panel, config.factor_decay_window)
    forward_monitor = build_forward_monitor(joined, returns)
    exposure_monitor = build_exposure_monitor(portfolio, config)
    accuracy_monitor = compute_accuracy_monitor(price_panel, config)
    kill_switch_report = build_kill_switch_report(returns, accuracy_monitor, config)
    returns = returns.merge(kill_switch_report[["rebalance_date", "kill_switch", "reason"]], on="rebalance_date", how="left")
    return BacktestArtifacts(
        returns,
        summary,
        regime_summary,
        decay_summary,
        forward_monitor,
        exposure_monitor,
        accuracy_monitor,
        kill_switch_report,
    )


def build_factor_decay(price_panel: pd.DataFrame, window: int) -> pd.DataFrame:
    factor_columns = [column for column in ["value_score", "quality_score", "momentum_score", "revisions_score", "differentiated_score", "composite_score"] if column in price_panel.columns]
    if not factor_columns:
        return pd.DataFrame()
    panel = price_panel[["company_id", "rebalance_date", "price"] + factor_columns].copy()
    panel["forward_return"] = panel.groupby("company_id")["price"].shift(-1) / panel["price"] - 1
    rows = []
    for factor in factor_columns:
        by_date = panel.groupby("rebalance_date").apply(
            lambda frame: frame[[factor, "forward_return"]].corr().iloc[0, 1]
            if frame[[factor, "forward_return"]].dropna().shape[0] >= 3
            else np.nan
        )
        rolling_ic = by_date.rolling(window).mean()
        for date, ic in rolling_ic.items():
            rows.append({"rebalance_date": date, "factor": factor, "rolling_ic": ic})
    return pd.DataFrame(rows)


def build_forward_monitor(joined: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    if joined.empty:
        return pd.DataFrame()
    monitor = joined.copy()
    monitor["signal_strength_bucket"] = pd.qcut(
        monitor["composite_score"].rank(method="first"),
        q=min(5, max(len(monitor), 1)),
        labels=False,
        duplicates="drop",
    )
    by_date = monitor.groupby("rebalance_date").agg(
        realized_forward_return=("gross_contribution", "sum"),
        avg_signal_strength=("composite_score", "mean"),
        average_forward_return=("forward_return", "mean"),
        signal_count=("ticker", "count"),
    ).reset_index()
    drift = by_date.merge(returns[["rebalance_date", "net_return"]], on="rebalance_date", how="left")
    drift["performance_drift"] = drift["net_return"] - drift["average_forward_return"].fillna(0.0)
    drift["prediction_error"] = drift["avg_signal_strength"] - drift["average_forward_return"].fillna(0.0)
    return drift
