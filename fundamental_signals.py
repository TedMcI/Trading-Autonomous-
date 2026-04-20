"""
fundamental_signals.py
─────────────────────────────────────────────────────────
Automatically fetches the 9 key metrics for every ticker
in the pipeline using yfinance, then returns a score
adjustment that gets blended into the composite score
before trades are placed.

Metrics collected:
  1. PEG Ratio
  2. Forward P/E
  3. EV / EBITDA
  4. Revenue Growth (estimated)
  5. EPS Growth (estimated)
  6. Analyst Target Price vs Current Price (upside %)
  7. Analyst Recommendation score
  8. Total Debt / EBITDA
  9. Beta
"""
from __future__ import annotations

import logging
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)

# ── How much the fundamental overlay shifts the final score ──
OVERLAY_WEIGHT = 0.20   # 20% of final score comes from these signals

# ── Score thresholds ─────────────────────────────────────────
RULES = {
    # field            (good_threshold, bad_threshold, direction, max_adj)
    # direction: 'low'  = lower is better (like P/E, debt)
    #            'high' = higher is better (like growth, upside)
    "peg_ratio":       (1.0,  3.0,  "low",  0.15),
    "forward_pe":      (15.0, 35.0, "low",  0.10),
    "ev_ebitda":       (10.0, 25.0, "low",  0.08),
    "revenue_growth":  (15.0, 0.0,  "high", 0.12),
    "eps_growth":      (15.0, 0.0,  "high", 0.12),
    "upside_pct":      (15.0, -5.0, "high", 0.15),
    "debt_ebitda":     (2.0,  5.0,  "low",  0.10),
    "beta":            (1.5,  2.5,  "low",  0.05),
}

REC_SCORES = {
    "strong buy":   0.15,
    "strongbuy":    0.15,
    "buy":          0.08,
    "outperform":   0.08,
    "overweight":   0.08,
    "hold":         0.00,
    "neutral":      0.00,
    "underperform": -0.08,
    "underweight":  -0.08,
    "sell":         -0.15,
    "strong sell":  -0.15,
    "strongsell":   -0.15,
}


# ══════════════════════════════════════════════════════════
# SINGLE TICKER FETCH
# ══════════════════════════════════════════════════════════
def _fetch_one(ticker: str) -> dict:
    """Fetch all 9 metrics for one ticker. Returns {} on failure."""
    try:
        info = yf.Ticker(ticker).info
        if not info or info.get("regularMarketPrice") is None:
            return {}

        price  = info.get("currentPrice") or info.get("regularMarketPrice")
        target = info.get("targetMeanPrice")
        ebitda = info.get("ebitda")
        debt   = info.get("totalDebt")

        upside = None
        if price and target and price > 0:
            upside = (target - price) / price * 100

        debt_ebitda = None
        if debt and ebitda and ebitda > 0:
            debt_ebitda = debt / ebitda

        rev_g  = info.get("revenueGrowth")
        earn_g = info.get("earningsGrowth")

        return {
            "ticker":          ticker,
            "peg_ratio":       info.get("pegRatio"),
            "forward_pe":      info.get("forwardPE"),
            "ev_ebitda":       info.get("enterpriseToEbitda"),
            "revenue_growth":  rev_g * 100  if rev_g  is not None else None,
            "eps_growth":      earn_g * 100 if earn_g is not None else None,
            "analyst_target":  target,
            "current_price":   price,
            "upside_pct":      upside,
            "recommendation":  info.get("recommendationKey", ""),
            "debt_ebitda":     debt_ebitda,
            "beta":            info.get("beta"),
        }
    except Exception as e:
        logger.debug("Fetch failed for %s: %s", ticker, e)
        return {}


# ══════════════════════════════════════════════════════════
# BATCH FETCH (parallel)
# ══════════════════════════════════════════════════════════
def fetch_fundamental_signals(
    tickers: list[str],
    max_workers: int = 10,
    delay: float = 0.05,
) -> pd.DataFrame:
    """
    Fetch metrics for all tickers in parallel.
    Returns a DataFrame with one row per ticker.
    """
    logger.info("Fetching fundamental signals for %d tickers...", len(tickers))
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_one, t): t for t in tickers}
        done = 0
        for future in as_completed(futures):
            data = future.result()
            if data:
                results.append(data)
            done += 1
            if done % 50 == 0:
                logger.info("  Fetched %d / %d", done, len(tickers))
            time.sleep(delay)

    if not results:
        logger.warning("No fundamental signals fetched.")
        return pd.DataFrame()

    df = pd.DataFrame(results)
    logger.info("Fundamental signals: %d / %d tickers returned data", len(df), len(tickers))
    return df


# ══════════════════════════════════════════════════════════
# SCORE OVERLAY
# ══════════════════════════════════════════════════════════
def _rule_adjustment(value, good_thresh, bad_thresh, direction, max_adj) -> float:
    """
    Maps a metric value onto [-max_adj, +max_adj].
    'low'  direction: below good_thresh = positive, above bad_thresh = negative
    'high' direction: above good_thresh = positive, below bad_thresh = negative
    """
    if value is None or np.isnan(float(value)):
        return 0.0
    v = float(value)

    if direction == "low":
        if v <= good_thresh:
            return max_adj
        elif v >= bad_thresh:
            return -max_adj
        else:
            span = bad_thresh - good_thresh
            return max_adj * (1 - (v - good_thresh) / span)
    else:  # high
        if v >= good_thresh:
            return max_adj
        elif v <= bad_thresh:
            return -max_adj
        else:
            span = good_thresh - bad_thresh if good_thresh != bad_thresh else 1
            return max_adj * ((v - bad_thresh) / span)


def compute_overlay_scores(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn raw metrics into a single overlay_score per ticker in [-1, 1].
    """
    if fund_df.empty:
        return pd.DataFrame(columns=["ticker", "overlay_score"])

    rows = []
    for _, row in fund_df.iterrows():
        adj = 0.0
        count = 0

        # Numeric rules
        for field, (good, bad, direction, max_adj) in RULES.items():
            val = row.get(field)
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                adj += _rule_adjustment(val, good, bad, direction, max_adj)
                count += 1

        # Recommendation
        rec = str(row.get("recommendation", "")).lower().strip()
        adj += REC_SCORES.get(rec, 0.0)

        # Normalise to [-1, 1]
        max_possible = sum(v[3] for v in RULES.values()) + 0.15
        score = np.clip(adj / max_possible, -1.0, 1.0)

        rows.append({"ticker": row["ticker"], "overlay_score": round(score, 4)})

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════
# MAIN INTEGRATION FUNCTION
# ══════════════════════════════════════════════════════════
def apply_fundamental_overlay(
    scored_df: pd.DataFrame,
    output_dir: str = "./outputs",
    overlay_weight: float = OVERLAY_WEIGHT,
) -> pd.DataFrame:
    """
    Called by the daily pipeline after factor scoring.

    1. Fetches metrics for every ticker in scored_df
    2. Computes overlay_score
    3. Blends: final_score = (1 - w) * score + w * overlay_score
    4. Saves raw metrics to outputs/fundamental_signals.csv
    5. Returns adjusted scored_df
    """
    if scored_df.empty:
        return scored_df

    tickers = scored_df["ticker"].dropna().unique().tolist()

    # Fetch
    fund_df = fetch_fundamental_signals(tickers)

    if fund_df.empty:
        logger.warning("Fundamental overlay skipped — no data returned.")
        return scored_df

    # Save raw metrics for the dashboard
    import os
    os.makedirs(output_dir, exist_ok=True)
    fund_df.to_csv(os.path.join(output_dir, "fundamental_signals.csv"), index=False)
    logger.info("Saved fundamental_signals.csv (%d rows)", len(fund_df))

    # Compute overlay scores
    overlay_df = compute_overlay_scores(fund_df)

    # Merge into scored_df
    out = scored_df.merge(overlay_df, on="ticker", how="left")
    out["overlay_score"] = out["overlay_score"].fillna(0.0)

    # Blend scores
    base_score = out["score"]
    out["score"] = (
        (1 - overlay_weight) * base_score
        + overlay_weight * out["overlay_score"]
    ).round(4)

    # Also merge in raw metric columns for dashboard display
    metric_cols = [
        "ticker", "peg_ratio", "forward_pe", "ev_ebitda",
        "revenue_growth", "eps_growth", "upside_pct",
        "analyst_target", "current_price", "recommendation",
        "debt_ebitda", "beta",
    ]
    available = [c for c in metric_cols if c in fund_df.columns]
    out = out.merge(fund_df[available], on="ticker", how="left")

    improved = (out["score"] > base_score).sum()
    downgraded = (out["score"] < base_score).sum()
    logger.info(
        "Overlay applied: %d upgraded, %d downgraded (weight=%.0f%%)",
        improved, downgraded, overlay_weight * 100,
    )

    return out
