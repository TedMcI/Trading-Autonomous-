"""Point-in-time panel builder.

Every merge is strictly as-of: data is only joined to a price row when
it was KNOWN by that price date, preventing lookahead bias.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import SystemConfig


def _coerce_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.tz_localize(None)


def _asof_merge(left, right, on_ticker, left_date, right_date, suffix="_r"):
    """Point-in-time merge: join most recent right row where right_date <= left_date."""
    if right.empty:
        return left

    right_sorted = right.sort_values([on_ticker, right_date])
    frames = []

    for ticker, grp_left in left.groupby(on_ticker, sort=False):
        grp_right = right_sorted[right_sorted[on_ticker] == ticker]
        if grp_right.empty:
            frames.append(grp_left)
            continue

        merged = pd.merge_asof(
            grp_left.sort_values(left_date),
            grp_right.sort_values(right_date).rename(columns={right_date: "__right_date"}),
            left_on=left_date,
            right_on="__right_date",
            by=on_ticker,
            direction="backward",
            suffixes=("", suffix),
        ).drop(columns=["__right_date"], errors="ignore")

        frames.append(merged)

    return pd.concat(frames, ignore_index=True) if frames else left


def build_daily_asof_panel(datasets: dict, config: SystemConfig, logger: logging.Logger) -> pd.DataFrame:
    """Build a master panel where every row is (ticker, price_date) and
    all joined data was known on or before that price_date.
    """
    prices = datasets.get("prices")
    if prices is None or prices.empty:
        logger.error("No price data found - cannot build panel.")
        return pd.DataFrame()

    # 1. Prices
    master = prices.copy()
    master["date"] = _coerce_date(master["date"])
    master = master.dropna(subset=["ticker", "date", "close"]).sort_values(["ticker", "date"])
    logger.info("Price panel: %d rows, %d tickers", len(master), master["ticker"].nunique())

    # 2. Membership - filter to dates within membership window
    membership = datasets.get("membership")
    if membership is not None and not membership.empty:
        mem = membership.copy()
        mem["member_from"] = _coerce_date(mem["member_from"])
        mem["member_to"] = _coerce_date(mem["member_to"])
        master = master.merge(
            mem[["ticker", "member_from", "member_to", "index_name"]].drop_duplicates(),
            on="ticker", how="left",
        )
        master = master[
            master["member_from"].isna()
            | ((master["date"] >= master["member_from"])
               & (master["date"] <= master["member_to"].fillna(pd.Timestamp("2099-12-31"))))
        ].drop(columns=["member_from", "member_to"], errors="ignore")
        logger.info("After membership filter: %d rows", len(master))

    # 3. Classification - static, no date join needed
    classification = datasets.get("classification")
    if classification is not None and not classification.empty:
        cls_cols = [c for c in ["ticker", "sector", "industry", "subindustry"] if c in classification.columns]
        cls = classification[cls_cols].drop_duplicates("ticker")
        master = master.merge(cls, on="ticker", how="left")
        logger.info("Sector classification joined for %d tickers", cls["ticker"].nunique())

    # 4. Fundamentals - as-of join with mandatory filing lag
    fundamentals = datasets.get("fundamentals")
    if fundamentals is not None and not fundamentals.empty:
        fund = fundamentals.copy()
        for col in ["filing_date", "as_of_date", "report_date"]:
            if col in fund.columns:
                fund[col] = _coerce_date(fund[col])
        date_col = next((c for c in ["filing_date", "as_of_date", "report_date"] if c in fund.columns), None)
        if date_col:
            fund["effective_date"] = fund[date_col] + pd.Timedelta(days=config.fundamental_lag_days)
            fund = fund[fund["effective_date"] >= (pd.Timestamp.now() - pd.Timedelta(days=config.max_fundamental_age_days))]
            master = _asof_merge(master, fund, on_ticker="ticker", left_date="date", right_date="effective_date", suffix="_fund")
            logger.info("Fundamentals joined point-in-time (lag=%d days, %d rows)", config.fundamental_lag_days, len(fund))
        else:
            logger.warning("Fundamentals have no recognisable date column - skipping.")

    # 5. Estimates - as-of join on snapshot_date
    estimates = datasets.get("estimates")
    if estimates is not None and not estimates.empty:
        est = estimates.copy()
        for col in ["snapshot_date", "estimate_date", "as_of_date"]:
            if col in est.columns:
                est[col] = _coerce_date(est[col])
        date_col = next((c for c in ["snapshot_date", "estimate_date", "as_of_date"] if c in est.columns), None)
        if date_col:
            est = est[est[date_col] >= (pd.Timestamp.now() - pd.Timedelta(days=config.max_estimate_age_days))]
            master = _asof_merge(master, est, on_ticker="ticker", left_date="date", right_date=date_col, suffix="_est")
            logger.info("Estimates joined point-in-time (%d rows)", len(est))
        else:
            logger.warning("Estimates have no recognisable date column - skipping.")

    # 6. Earnings - attach days_to/since and surprise
    earnings = datasets.get("earnings")
    if earnings is not None and not earnings.empty:
        earn = earnings.copy()
        if "earnings_date" in earn.columns:
            earn["earnings_date"] = _coerce_date(earn["earnings_date"])
            earn = earn.sort_values(["ticker", "earnings_date"])
            rows = []
            for ticker, grp_price in master.groupby("ticker", sort=False):
                grp_earn = earn[earn["ticker"] == ticker]
                if grp_earn.empty:
                    rows.append(grp_price)
                    continue
                result = grp_price.copy()
                for idx, row in result.iterrows():
                    price_date = row["date"]
                    future = grp_earn[grp_earn["earnings_date"] >= price_date]
                    past = grp_earn[grp_earn["earnings_date"] < price_date]
                    if not future.empty:
                        result.loc[idx, "days_to_earnings"] = (future.iloc[0]["earnings_date"] - price_date).days
                    if not past.empty:
                        last_earn = past.iloc[-1]
                        result.loc[idx, "days_since_earnings"] = (price_date - last_earn["earnings_date"]).days
                        if "eps_surprise_pct" in last_earn.index:
                            result.loc[idx, "eps_surprise_pct"] = last_earn["eps_surprise_pct"]
                rows.append(result)
            master = pd.concat(rows, ignore_index=True)
            logger.info("Earnings dates attached")

    # 7. Final clean-up
    master = master.loc[:, ~master.columns.duplicated()]
    master = master.dropna(subset=["ticker", "date"])
    master = master.sort_values(["ticker", "date"]).reset_index(drop=True)
    logger.info("Final panel: %d rows, %d tickers, %d columns", len(master), master["ticker"].nunique(), len(master.columns))
    return master
