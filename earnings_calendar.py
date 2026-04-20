"""
earnings_calendar.py
────────────────────────────────────────────────
Fetches upcoming earnings dates for all tickers
via yfinance and produces two outputs:

  days_to_earnings   : calendar days until next earnings
  days_since_earnings: calendar days since last earnings
  pre_earnings       : bool — within X days of earnings
  post_earnings      : bool — within Y days after earnings
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


def _fetch_earnings_one(ticker: str) -> dict:
    try:
        t = yf.Ticker(ticker)

        # Try calendar first
        cal = t.calendar
        next_date = None

        if cal is not None:
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                for col in ["Earnings Date", "earningsDate"]:
                    if col in cal.columns or col in cal.index:
                        try:
                            val = cal.loc[col] if col in cal.index else cal[col].iloc[0]
                            if hasattr(val, '__iter__') and not isinstance(val, str):
                                val = list(val)[0]
                            next_date = pd.to_datetime(val).date()
                        except Exception:
                            pass
                        if next_date:
                            break
            elif isinstance(cal, dict):
                for key in ["Earnings Date", "earningsDate"]:
                    val = cal.get(key)
                    if val:
                        try:
                            if isinstance(val, (list, tuple)):
                                val = val[0]
                            next_date = pd.to_datetime(val).date()
                            break
                        except Exception:
                            pass

        # Fallback: earnings dates from info
        if next_date is None:
            info = t.info or {}
            ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            if ts:
                try:
                    next_date = datetime.fromtimestamp(int(ts)).date()
                except Exception:
                    pass

        today = date.today()
        days_to   = (next_date - today).days if next_date and next_date >= today else None
        days_since = (today - next_date).days if next_date and next_date < today else None

        return {
            "ticker":            ticker,
            "next_earnings_date": str(next_date) if next_date else None,
            "days_to_earnings":  days_to,
            "days_since_earnings": days_since,
        }
    except Exception as exc:
        logger.debug("Earnings calendar failed for %s: %s", ticker, exc)
        return {"ticker": ticker, "next_earnings_date": None,
                "days_to_earnings": None, "days_since_earnings": None}


def fetch_earnings_calendar(
    tickers: list[str],
    max_workers: int = 15,
    delay: float = 0.03,
) -> pd.DataFrame:
    """
    Fetch earnings dates for all tickers in parallel.
    Returns DataFrame with: ticker, next_earnings_date, days_to_earnings, days_since_earnings
    """
    logger.info("Fetching earnings calendar for %d tickers...", len(tickers))
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_earnings_one, t): t for t in tickers}
        done = 0
        for future in as_completed(futures):
            results.append(future.result())
            done += 1
            if done % 100 == 0:
                logger.info("  Earnings: %d / %d done", done, len(tickers))
            time.sleep(delay)

    df = pd.DataFrame(results)
    upcoming = df["days_to_earnings"].notna().sum()
    logger.info("Earnings calendar done. %d tickers have upcoming earnings", upcoming)
    return df


def apply_earnings_risk_controls(
    portfolio: pd.DataFrame,
    earnings_df: pd.DataFrame,
    pre_earnings_days: int = 7,
    pre_earnings_reduction: float = 0.50,
    post_earnings_drift_days: int = 20,
    block_new_entries: bool = False,
) -> pd.DataFrame:
    """
    Apply earnings-aware position sizing:
      - Reduce weight by pre_earnings_reduction for stocks near earnings
      - Optionally block new entries entirely near earnings
      - Track post-earnings drift window
    """
    if portfolio.empty or earnings_df.empty:
        return portfolio

    out = portfolio.merge(
        earnings_df[["ticker", "next_earnings_date", "days_to_earnings", "days_since_earnings"]],
        on="ticker", how="left"
    )

    pre_mask = (
        out["days_to_earnings"].notna() &
        (out["days_to_earnings"] >= 0) &
        (out["days_to_earnings"] <= pre_earnings_days)
    )

    if block_new_entries:
        out.loc[pre_mask, "target_weight"] = 0.0
        logger.info("Earnings block: zeroed %d positions near earnings", pre_mask.sum())
    else:
        out.loc[pre_mask, "target_weight"] *= (1.0 - pre_earnings_reduction)
        if pre_mask.sum() > 0:
            logger.info(
                "Earnings risk: reduced %d positions by %.0f%% (within %d days of earnings)",
                pre_mask.sum(), pre_earnings_reduction * 100, pre_earnings_days,
            )

    # Mark post-earnings drift window
    post_mask = (
        out["days_since_earnings"].notna() &
        (out["days_since_earnings"] >= 0) &
        (out["days_since_earnings"] <= post_earnings_drift_days)
    )
    out["in_pead_window"] = post_mask

    # Renormalize
    total = out["target_weight"].sum()
    if total > 0:
        out["target_weight"] /= total

    return out
