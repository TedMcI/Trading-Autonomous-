from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SystemConfig


def build_exposure_monitor(portfolio: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    if portfolio.empty:
        return pd.DataFrame(columns=["rebalance_date", "gross_exposure", "net_exposure", "capital_deployed", "deployment_warning"])
    exposure = (
        portfolio.groupby("rebalance_date")
        .agg(
            gross_exposure=("target_weight", lambda series: series.abs().sum()),
            net_exposure=("target_weight", "sum"),
            long_count=("side", lambda series: int((series == "long").sum())),
            short_count=("side", lambda series: int((series == "short").sum())),
        )
        .reset_index()
    )
    exposure["capital_deployed"] = exposure["gross_exposure"].clip(upper=1.0)
    exposure["deployment_warning"] = exposure["capital_deployed"] < config.min_capital_deployed
    return exposure


def compute_accuracy_monitor(price_panel: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    if price_panel.empty or "composite_score" not in price_panel.columns:
        return pd.DataFrame()
    panel = price_panel[["company_id", "rebalance_date", "price", "composite_score"]].copy()
    panel["forward_return"] = (
        panel.groupby("company_id")["price"].shift(-(config.execution_delay_periods + 1))
        / panel.groupby("company_id")["price"].shift(-config.execution_delay_periods)
        - 1
    )
    rows = []
    for rebalance_date, subset in panel.groupby("rebalance_date"):
        valid = subset[["composite_score", "forward_return"]].dropna()
        if len(valid) < 5:
            corr = np.nan
            hit_rate = np.nan
        else:
            corr = valid["composite_score"].corr(valid["forward_return"])
            hit_rate = (np.sign(valid["composite_score"]) == np.sign(valid["forward_return"])).mean()
        rows.append(
            {
                "rebalance_date": rebalance_date,
                "cross_sectional_ic": corr,
                "directional_hit_rate": hit_rate,
                "coverage": len(valid),
            }
        )
    accuracy = pd.DataFrame(rows)
    accuracy["rolling_ic"] = accuracy["cross_sectional_ic"].rolling(config.recent_performance_window, min_periods=1).mean()
    accuracy["rolling_hit_rate"] = accuracy["directional_hit_rate"].rolling(config.recent_performance_window, min_periods=1).mean()
    return accuracy


def apply_capital_allocation_controls(
    returns: pd.DataFrame,
    config: SystemConfig,
) -> pd.DataFrame:
    if returns.empty:
        return returns
    controlled = returns.copy()
    controlled["rolling_return"] = controlled["net_return"].rolling(config.recent_performance_window, min_periods=1).mean()
    controlled["peak_equity"] = controlled["equity_curve"].cummax()
    controlled["drawdown"] = controlled["equity_curve"] / controlled["peak_equity"] - 1
    controlled["drawdown_scale"] = (
        1.0 + controlled["drawdown"] / max(config.drawdown_scaling_threshold, 1e-6)
    ).clip(lower=config.drawdown_exposure_floor, upper=1.0)
    controlled["performance_scale"] = np.where(
        controlled["rolling_return"] < config.recent_performance_floor,
        0.5,
        1.0,
    )
    controlled["exposure_scale"] = (controlled["drawdown_scale"] * controlled["performance_scale"]).clip(lower=0.0, upper=1.0)
    controlled["scaled_net_return"] = controlled["net_return"] * controlled["exposure_scale"]
    controlled["scaled_equity_curve"] = (1 + controlled["scaled_net_return"].fillna(0.0)).cumprod()
    return controlled


def build_kill_switch_report(
    returns: pd.DataFrame,
    accuracy_monitor: pd.DataFrame,
    config: SystemConfig,
) -> pd.DataFrame:
    if returns.empty:
        return pd.DataFrame(columns=["rebalance_date", "kill_switch", "reason"])
    merged = returns.merge(
        accuracy_monitor[["rebalance_date", "rolling_ic", "rolling_hit_rate"]] if not accuracy_monitor.empty else pd.DataFrame(columns=["rebalance_date", "rolling_ic", "rolling_hit_rate"]),
        on="rebalance_date",
        how="left",
    )
    merged["peak_equity"] = merged["scaled_equity_curve"].cummax() if "scaled_equity_curve" in merged.columns else merged["equity_curve"].cummax()
    merged["scaled_drawdown"] = (
        merged["scaled_equity_curve"] / merged["peak_equity"] - 1 if "scaled_equity_curve" in merged.columns else merged["equity_curve"] / merged["peak_equity"] - 1
    )
    merged["underperformance_flag"] = merged["rolling_hit_rate"].fillna(1.0) < config.kill_switch_hit_rate_floor
    merged["underperformance_streak"] = merged["underperformance_flag"].astype(int).groupby((~merged["underperformance_flag"]).cumsum()).cumsum()
    merged["kill_switch"] = (
        (merged["scaled_drawdown"] <= -config.kill_switch_drawdown)
        | (merged["underperformance_streak"] >= config.kill_switch_underperformance_months)
    )
    merged["reason"] = np.where(
        merged["scaled_drawdown"] <= -config.kill_switch_drawdown,
        "drawdown_limit",
        np.where(merged["underperformance_streak"] >= config.kill_switch_underperformance_months, "signal_degradation", "ok"),
    )
    return merged[["rebalance_date", "kill_switch", "reason", "scaled_drawdown", "rolling_ic", "rolling_hit_rate"]]
