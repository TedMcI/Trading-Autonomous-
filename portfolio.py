from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .config import SystemConfig


def apply_sector_caps(candidates: pd.DataFrame, weight_per_name: float, max_sector_weight: float) -> pd.DataFrame:
    accepted: List[pd.Series] = []
    sector_totals: Dict[str, float] = {}
    for _, row in candidates.iterrows():
        sector = row.get("sector", "Unknown")
        proposed = sector_totals.get(sector, 0.0) + weight_per_name
        if proposed <= max_sector_weight + 1e-9:
            sector_totals[sector] = proposed
            accepted.append(row)
    return pd.DataFrame(accepted)


def percentile_rank(frame: pd.DataFrame, descending: bool) -> pd.Series:
    rank = frame["composite_score"].rank(ascending=not descending, method="first")
    return rank / max(len(frame), 1)


def add_selection_metadata(subset: pd.DataFrame) -> pd.DataFrame:
    working = subset.sort_values("composite_score", ascending=False).copy()
    working["long_rank_pct"] = percentile_rank(working, descending=True)
    working["short_rank_pct"] = percentile_rank(working.sort_values("composite_score", ascending=True), descending=False).reindex(working.index)
    return working


def trade_is_blocked_for_earnings(row: pd.Series, config: SystemConfig) -> bool:
    days_to_earnings = row.get("days_to_earnings")
    return pd.notna(days_to_earnings) and 0 <= days_to_earnings <= config.earnings_pre_entry_buffer_days


def should_exit_position(row: pd.Series, state: dict, config: SystemConfig) -> tuple[bool, str]:
    if state["side"] == "long" and row.get("long_rank_pct", 1.0) > config.long_exit_percentile:
        return True, "rank_deterioration"
    if state["side"] == "short" and row.get("short_rank_pct", 1.0) > config.short_exit_percentile:
        return True, "rank_deterioration"
    momentum = row.get("momentum_6_1")
    if pd.notna(momentum):
        if state["side"] == "long" and momentum < config.momentum_reversal_threshold:
            return True, "momentum_reversal"
        if state["side"] == "short" and momentum > abs(config.momentum_reversal_threshold):
            return True, "momentum_reversal"
    if state["drawdown"] <= -config.max_position_drawdown:
        return True, "max_drawdown"
    if state["holding_periods"] >= config.max_holding_periods:
        return True, "time_exit"
    return False, "hold"


def reduce_weight_for_earnings(row: pd.Series, config: SystemConfig) -> float:
    days_to_earnings = row.get("days_to_earnings")
    if pd.notna(days_to_earnings) and 0 <= days_to_earnings <= config.earnings_reduce_buffer_days:
        return 0.5
    return 1.0


def select_candidates(
    subset: pd.DataFrame,
    previous_tickers: set[str],
    target_count: int,
    buffer: float,
    side: str,
    config: SystemConfig,
) -> pd.DataFrame:
    if target_count <= 0 or subset.empty:
        return subset.iloc[0:0].copy()
    ascending = side == "short"
    ordered = subset.sort_values("composite_score", ascending=ascending).copy()
    score_filter = ordered["composite_score"].abs() >= config.min_entry_score
    pct_column = "long_rank_pct" if side == "long" else "short_rank_pct"
    percentile_cutoff = config.long_entry_percentile if side == "long" else config.short_entry_percentile
    ordered = ordered[score_filter & (ordered[pct_column] <= percentile_cutoff)]
    if ordered.empty:
        return ordered
    buffer_count = max(target_count, int(round(target_count * (1 + buffer))))
    sticky = ordered[ordered["ticker"].isin(previous_tickers)].head(buffer_count)
    selected = sticky.head(target_count).copy()
    if len(selected) < target_count:
        openings = ordered[
            ~ordered["ticker"].isin(set(selected["ticker"]))
            & ~ordered.apply(lambda row: trade_is_blocked_for_earnings(row, config), axis=1)
        ].head(target_count - len(selected))
        selected = pd.concat([selected, openings], ignore_index=True)
    return selected.head(target_count)


def build_target_portfolios(scored_panel: pd.DataFrame, config: SystemConfig) -> pd.DataFrame:
    portfolio_rows = []
    position_state: Dict[str, dict] = {}
    previous_longs: set[str] = set()
    previous_shorts: set[str] = set()

    for rebalance_date, subset in scored_panel.groupby("rebalance_date"):
        eligible = add_selection_metadata(subset[subset["eligible"].fillna(False)].copy())
        if eligible.empty:
            continue

        current_rows = {row["ticker"]: row for _, row in eligible.iterrows()}
        survivors: List[pd.Series] = []
        exited_tickers: set[str] = set()
        for ticker, state in list(position_state.items()):
            row = current_rows.get(ticker)
            if row is None:
                del position_state[ticker]
                continue
            current_price = row["price"]
            side_return = current_price / state["entry_price"] - 1 if state["side"] == "long" else state["entry_price"] / current_price - 1
            state["peak_return"] = max(state["peak_return"], side_return)
            state["drawdown"] = side_return - state["peak_return"]
            state["holding_periods"] += 1
            exit_now, exit_reason = should_exit_position(row, state, config)
            if exit_now:
                exited_tickers.add(ticker)
                del position_state[ticker]
                continue
            row = row.copy()
            row["side"] = state["side"]
            row["entry_date"] = state["entry_date"]
            row["entry_price"] = state["entry_price"]
            row["exit_reason"] = exit_reason
            survivors.append(row)

        long_survivors = {row["ticker"] for row in survivors if row["side"] == "long"}
        short_survivors = {row["ticker"] for row in survivors if row["side"] == "short"}
        long_candidates = select_candidates(
            eligible,
            previous_longs.union(long_survivors),
            config.max_names,
            config.turnover_buffer,
            "long",
            config,
        )
        long_candidates = long_candidates[~long_candidates["ticker"].isin(short_survivors)]
        short_pool = eligible[~eligible["ticker"].isin(set(long_candidates["ticker"]).union(long_survivors))]
        short_candidates = select_candidates(
            short_pool,
            previous_shorts.union(short_survivors),
            config.short_names,
            config.turnover_buffer,
            "short",
            config,
        )

        additions: List[pd.DataFrame] = []
        for side, candidates, current_set in [("long", long_candidates, long_survivors), ("short", short_candidates, short_survivors)]:
            new_rows = []
            target_total = config.max_names if side == "long" else config.short_names
            capacity = max(target_total - len(current_set), 0)
            for _, row in candidates.iterrows():
                if len(new_rows) >= capacity:
                    break
                if row["ticker"] in current_set or row["ticker"] in exited_tickers:
                    continue
                position_state[row["ticker"]] = {
                    "side": side,
                    "entry_date": rebalance_date,
                    "entry_price": row["price"],
                    "peak_return": 0.0,
                    "drawdown": 0.0,
                    "holding_periods": 0,
                }
                row = row.copy()
                row["side"] = side
                row["entry_date"] = rebalance_date
                row["entry_price"] = row["price"]
                row["exit_reason"] = "new_entry"
                new_rows.append(row)
            if new_rows:
                additions.append(pd.DataFrame(new_rows))

        selected_frames = []
        if survivors:
            selected_frames.append(pd.DataFrame(survivors))
        selected_frames.extend(additions)
        if not selected_frames:
            previous_longs = set()
            previous_shorts = set()
            continue

        selected = pd.concat(selected_frames, ignore_index=True)
        selected = apply_sector_caps(selected, 1.0 / max(len(selected), 1), config.max_sector_weight)
        if selected.empty:
            continue
        selected_tickers = set(selected["ticker"])
        for ticker in list(position_state):
            if ticker not in selected_tickers:
                del position_state[ticker]
        selected["weight_multiplier"] = selected.apply(lambda row: reduce_weight_for_earnings(row, config), axis=1)
        selected["gross_target"] = 1.0 / len(selected)
        selected["target_weight"] = selected["gross_target"] * selected["weight_multiplier"]
        long_total = selected.loc[selected["side"] == "long", "target_weight"].sum()
        short_total = selected.loc[selected["side"] == "short", "target_weight"].sum()
        if long_total != 0:
            selected.loc[selected["side"] == "long", "target_weight"] = selected.loc[selected["side"] == "long", "target_weight"] / long_total
        if short_total != 0:
            selected.loc[selected["side"] == "short", "target_weight"] = -selected.loc[selected["side"] == "short", "target_weight"] / short_total

        selected["rebalance_date"] = rebalance_date
        portfolio_rows.append(
            selected[
                [
                    "rebalance_date",
                    "company_id",
                    "ticker",
                    "sector",
                    "side",
                    "composite_score",
                    "long_rank_pct",
                    "short_rank_pct",
                    "target_weight",
                    "entry_date",
                    "entry_price",
                    "exit_reason",
                    "days_to_earnings",
                    "days_since_earnings",
                ]
            ]
        )
        previous_longs = set(selected.loc[selected["side"] == "long", "ticker"])
        previous_shorts = set(selected.loc[selected["side"] == "short", "ticker"])

    return pd.concat(portfolio_rows, ignore_index=True) if portfolio_rows else pd.DataFrame()


def compute_turnover(portfolio: pd.DataFrame) -> pd.DataFrame:
    if portfolio.empty:
        return portfolio
    portfolio = portfolio.sort_values(["rebalance_date", "ticker"]).copy()
    previous = pd.Series(dtype=float)
    turnover_records = []
    for _, subset in portfolio.groupby("rebalance_date"):
        current = subset.set_index("ticker")["target_weight"]
        aligned = pd.concat([current, previous], axis=1, keys=["current", "previous"]).fillna(0.0)
        turnover = float((aligned["current"] - aligned["previous"]).abs().sum() / 2)
        subset = subset.copy()
        subset["turnover"] = turnover
        turnover_records.append(subset)
        previous = current
    return pd.concat(turnover_records, ignore_index=True)
