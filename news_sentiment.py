"""
news_sentiment.py
────────────────────────────────────────────────
Fetches recent news headlines for each ticker
via yfinance and scores sentiment using simple
keyword analysis (no API key required).

For a richer signal, VADER or a small HuggingFace
model can be swapped in — see comments below.
"""
from __future__ import annotations

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# ── Keyword sentiment lexicon ──────────────────────────────
BULLISH_WORDS = {
    "beat", "beats", "record", "surge", "surges", "soar", "soars",
    "upgrade", "upgrades", "upgraded", "outperform", "buy", "strong",
    "growth", "profit", "raise", "raised", "raises", "positive",
    "exceed", "exceeds", "exceeded", "accelerat", "momentum",
    "expand", "expands", "partnership", "deal", "win", "wins",
    "bullish", "rally", "rallies", "higher", "above", "boost",
    "approve", "approved", "approval", "launch", "launches",
}

BEARISH_WORDS = {
    "miss", "misses", "missed", "decline", "declines", "fell", "fall",
    "drop", "drops", "loss", "losses", "cut", "cuts", "downgrade",
    "downgrades", "downgraded", "underperform", "sell", "weak",
    "warning", "warn", "warns", "layoff", "layoffs", "lawsuit",
    "investigation", "probe", "fine", "penalty", "recall", "bearish",
    "below", "lower", "disappoint", "disappoints", "disappointed",
    "concern", "concerns", "risk", "risks", "volatile",
}


def _score_headline(headline: str) -> float:
    """
    Returns a score in [-1, 1]:
      +1 = strongly bullish
      -1 = strongly bearish
       0 = neutral
    """
    if not headline:
        return 0.0

    words = re.findall(r"\b\w+\b", headline.lower())
    bull  = sum(1 for w in words if any(w.startswith(bw) for bw in BULLISH_WORDS))
    bear  = sum(1 for w in words if any(w.startswith(bw) for bw in BEARISH_WORDS))

    total = bull + bear
    if total == 0:
        return 0.0
    return np.clip((bull - bear) / total, -1.0, 1.0)


def _fetch_news_one(ticker: str, max_articles: int = 10) -> dict:
    """Fetch and score recent news for one ticker."""
    try:
        t    = yf.Ticker(ticker)
        news = t.news or []

        scores  = []
        headlines = []
        for article in news[:max_articles]:
            title = (
                article.get("title") or
                article.get("content", {}).get("title", "") or ""
            )
            if title:
                s = _score_headline(title)
                scores.append(s)
                headlines.append(title)

        if not scores:
            return {"ticker": ticker, "news_sentiment": 0.0, "news_count": 0, "headlines": []}

        # Recency-weighted: more recent articles count more
        weights = np.exp(-0.3 * np.arange(len(scores)))
        weighted_score = float(np.average(scores, weights=weights))

        return {
            "ticker":         ticker,
            "news_sentiment": round(weighted_score, 4),
            "news_count":     len(scores),
            "headlines":      headlines[:3],   # top 3 for display
        }

    except Exception as e:
        logger.debug("News fetch failed for %s: %s", ticker, e)
        return {"ticker": ticker, "news_sentiment": 0.0, "news_count": 0, "headlines": []}


def fetch_news_sentiment(
    tickers: list[str],
    max_workers: int = 15,
    delay: float = 0.02,
) -> pd.DataFrame:
    """
    Fetch sentiment scores for all tickers in parallel.
    Returns DataFrame with columns:
        ticker, news_sentiment, news_count, headlines
    """
    logger.info("Fetching news sentiment for %d tickers...", len(tickers))
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_fetch_news_one, t): t for t in tickers}
        done = 0
        for future in as_completed(futures):
            results.append(future.result())
            done += 1
            if done % 100 == 0:
                logger.info("  News: %d / %d done", done, len(tickers))
            time.sleep(delay)

    df = pd.DataFrame(results)
    logger.info(
        "News sentiment done. Avg score: %.3f  |  %d tickers had news",
        df["news_sentiment"].mean(),
        (df["news_count"] > 0).sum(),
    )
    return df


def apply_news_overlay(
    scored_df: pd.DataFrame,
    output_dir: str = "./outputs",
    news_weight: float = 0.10,
) -> pd.DataFrame:
    """
    Fetch news for all tickers, blend sentiment into score.
    news_weight: fraction of final score from news sentiment (default 10%)
    """
    if scored_df.empty:
        return scored_df

    tickers = scored_df["ticker"].dropna().unique().tolist()
    news_df = fetch_news_sentiment(tickers)

    if news_df.empty:
        return scored_df

    # Save for dashboard
    import os
    os.makedirs(output_dir, exist_ok=True)
    news_df.to_csv(f"{output_dir}/news_sentiment.csv", index=False)

    # Normalise news_sentiment to [-1, 1] cross-sectionally
    ns = news_df.set_index("ticker")["news_sentiment"]
    std = ns.std()
    if std > 1e-6:
        ns_norm = ((ns - ns.mean()) / std).clip(-2, 2) / 2
    else:
        ns_norm = ns * 0

    out = scored_df.merge(
        news_df[["ticker", "news_sentiment", "news_count"]],
        on="ticker", how="left"
    )
    out["news_sentiment"] = out["news_sentiment"].fillna(0.0)
    out["news_count"]     = out["news_count"].fillna(0).astype(int)

    # Map normalised score onto ticker index
    out["news_score_norm"] = out["ticker"].map(ns_norm).fillna(0.0)

    # Blend
    base = out["score"]
    out["score"] = ((1 - news_weight) * base + news_weight * out["news_score_norm"]).round(4)

    pos = (out["news_sentiment"] > 0.1).sum()
    neg = (out["news_sentiment"] < -0.1).sum()
    logger.info("News overlay: %d positive, %d negative sentiment tickers", pos, neg)

    return out
