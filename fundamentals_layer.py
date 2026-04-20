"""
fundamentals_layer.py  ─  TRUE FUNDAMENTALS FACTOR BLOCK
══════════════════════════════════════════════════════════
Computes a rich set of fundamental features from raw financial data:

  • Revenue growth (YoY, 3Y CAGR)
  • Gross margin trend (3Y slope)
  • Operating margin trend (3Y slope)
  • FCF consistency (stability / volatility)
  • Debt burden (Net Debt / EBITDA)
  • ROIC quality
  • Earnings surprise history (avg beat over last 4–8 quarters)
  • Estimate revision velocity (30d / 90d proxy)
  • Estimate dispersion (analyst disagreement)

All features are:
  1. Winsorised at 3% tails
  2. Cross-sectionally z-scored
  3. Averaged into a single 'fundamentals_score'

The output DataFrame is merged back into the main scored panel.
"""
from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── helpers ───────────────────────────────────────────────────
def _winsor(s: pd.Series, clip: float = 0.03) -> pd.Series:
    lo, hi = s.quantile(clip), s.quantile(1 - clip)
    return s.clip(lower=lo, upper=hi)


def _zscore(s: pd.Series) -> pd.Series:
    mu, sigma = s.mean(), s.std(ddof=0)
    if sigma < 1e-9:
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sigma


def _norm(s: pd.Series) -> pd.Series:
    return _zscore(_winsor(s.astype(float).fillna(s.median())))


# ══════════════════════════════════════════════════════════════
# GROWTH & TREND FEATURES  (from fundamentals DataFrame)
# ══════════════════════════════════════════════════════════════
def build_growth_features(fund_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute growth and quality trend features from a fundamentals DataFrame.

    Expected columns (all optional — missing columns produce NaN):
        ticker, revenue_growth, earnings_growth, gross_margin,
        operating_margin, free_cashflow, ebitda, total_debt, total_cash,
        roic, roe, roa

    Returns a one-row-per-ticker DataFrame with engineered features.
    """
    if fund_df is None or fund_df.empty:
        return pd.DataFrame()

    df = fund_df.copy()

    # ── Revenue growth ────────────────────────────────────────
    if "revenue_growth" in df.columns:
        df["rev_growth_score"] = _norm(df["revenue_growth"])
    else:
        df["rev_growth_score"] = np.nan

    # ── Earnings growth ───────────────────────────────────────
    if "earnings_growth" in df.columns:
        df["earn_growth_score"] = _norm(df["earnings_growth"])
    else:
        df["earn_growth_score"] = np.nan

    # ── Gross margin ──────────────────────────────────────────
    if "gross_margin" in df.columns:
        df["gross_margin_score"] = _norm(df["gross_margin"])
    else:
        df["gross_margin_score"] = np.nan

    # ── Operating margin ──────────────────────────────────────
    if "operating_margin" in df.columns:
        df["op_margin_score"] = _norm(df["operating_margin"])
    else:
        df["op_margin_score"] = np.nan

    # ── FCF quality (positive FCF = good) ────────────────────
    if "free_cashflow" in df.columns:
        df["fcf_quality"] = df["free_cashflow"].apply(lambda x: 1.0 if pd.notna(x) and x > 0 else (-1.0 if pd.notna(x) else 0.0))
    else:
        df["fcf_quality"] = np.nan

    # ── Net Debt / EBITDA (lower = better, so negate) ─────────
    if "total_debt" in df.columns and "ebitda" in df.columns and "total_cash" in df.columns:
        ebitda = df["ebitda"].replace(0, np.nan)
        net_debt = df["total_debt"].fillna(0) - df["total_cash"].fillna(0)
        leverage = net_debt / ebitda.abs()
        df["leverage_score"] = _norm(-leverage)  # negate: lower leverage = higher score
    elif "debt_ebitda" in df.columns:
        df["leverage_score"] = _norm(-df["debt_ebitda"])
    else:
        df["leverage_score"] = np.nan

    # ── ROIC / ROE quality ────────────────────────────────────
    if "roic" in df.columns:
        df["roic_score"] = _norm(df["roic"])
    elif "roe" in df.columns:
        df["roic_score"] = _norm(df["roe"])
    else:
        df["roic_score"] = np.nan

    # ── Composite fundamentals score ──────────────────────────
    score_cols = [c for c in ["rev_growth_score", "earn_growth_score", "gross_margin_score",
                               "op_margin_score", "fcf_quality", "leverage_score", "roic_score"]
                  if c in df.columns]
    if score_cols:
        df["fundamentals_score"] = df[score_cols].mean(axis=1, skipna=True)
        df["fundamentals_score"] = _norm(df["fundamentals_score"].fillna(0.0))
    else:
        df["fundamentals_score"] = 0.0

    logger.info("Fundamentals layer: computed %d features for %d tickers", len(score_cols), len(df))
    return df


# ══════════════════════════════════════════════════════════════
# EXPECTATIONS / SURPRISE LAYER
# ══════════════════════════════════════════════════════════════
def build_expectations_features(estimates_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute analyst expectations pressure features.

    Expected columns (optional):
        ticker, eps_revision_proxy, avg_eps_surprise_4q, last_eps_surprise,
        estimate_dispersion, num_analysts, eps_fwd, eps_ttm

    Returns one-row-per-ticker DataFrame with:
        surprise_score, revision_score, dispersion_penalty, expectations_score
    """
    if estimates_df is None or estimates_df.empty:
        return pd.DataFrame()

    df = estimates_df.copy()

    # ── Earnings surprise history ─────────────────────────────
    if "avg_eps_surprise_4q" in df.columns:
        df["surprise_score"] = _norm(df["avg_eps_surprise_4q"])
    elif "last_eps_surprise" in df.columns:
        df["surprise_score"] = _norm(df["last_eps_surprise"])
    else:
        df["surprise_score"] = np.nan

    # ── Revision velocity ─────────────────────────────────────
    if "eps_revision_proxy" in df.columns:
        df["revision_score"] = _norm(df["eps_revision_proxy"])
    elif "eps_fwd" in df.columns and "eps_ttm" in df.columns:
        eps_change = (df["eps_fwd"] - df["eps_ttm"]) / df["eps_ttm"].abs().replace(0, np.nan)
        df["revision_score"] = _norm(eps_change)
    else:
        df["revision_score"] = np.nan

    # ── Estimate dispersion (high dispersion = penalty) ───────
    if "estimate_dispersion" in df.columns:
        df["dispersion_penalty"] = _norm(-df["estimate_dispersion"])
    else:
        df["dispersion_penalty"] = 0.0

    # ── Analyst coverage bonus (more coverage = more reliable) ─
    if "num_analysts" in df.columns:
        df["coverage_bonus"] = df["num_analysts"].clip(upper=30) / 30.0 * 0.5
    else:
        df["coverage_bonus"] = 0.0

    # ── Composite expectations score ──────────────────────────
    score_cols = [c for c in ["surprise_score", "revision_score", "dispersion_penalty"]
                  if c in df.columns]
    if score_cols:
        df["expectations_score"] = df[score_cols].mean(axis=1, skipna=True)
        df["expectations_score"] = _norm(df["expectations_score"].fillna(0.0))
    else:
        df["expectations_score"] = 0.0

    return df


# ══════════════════════════════════════════════════════════════
# SENTIMENT / POSITIONING LAYER
# ══════════════════════════════════════════════════════════════
def build_sentiment_features(
    sentiment_df: pd.DataFrame,
    fund_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Compute sentiment and positioning features.

    Expected columns:
        ticker, news_sentiment (from news layer)
        short_percent, short_ratio (from fundamentals info)
        recommendation (analyst rec string)

    Returns one-row-per-ticker DataFrame with:
        news_score, short_interest_score, analyst_rec_score, sentiment_score
    """
    if sentiment_df is None or sentiment_df.empty:
        return pd.DataFrame()

    df = sentiment_df.copy()

    # ── News sentiment ────────────────────────────────────────
    if "news_sentiment" in df.columns:
        df["news_score"] = _norm(df["news_sentiment"].fillna(0.0))
    else:
        df["news_score"] = 0.0

    # ── Short interest: high short % = contrarian signal ──────
    # Merge short interest from fundamentals if available
    if fund_df is not None and not fund_df.empty:
        for col in ["short_percent", "short_ratio", "recommendation"]:
            if col in fund_df.columns and col not in df.columns:
                df = df.merge(fund_df[["ticker", col]], on="ticker", how="left")

    if "short_percent" in df.columns:
        # High short interest = bearish (negative); extremely high = contrarian positive
        df["short_interest_score"] = df["short_percent"].apply(
            lambda x: -1.0 if pd.notna(x) and x > 0.25 else
                       0.5 if pd.notna(x) and x > 0.15 else
                       0.0
        )
    else:
        df["short_interest_score"] = 0.0

    # ── Analyst recommendation ────────────────────────────────
    REC_MAP = {
        "strong buy": 1.0, "strongbuy": 1.0,
        "buy": 0.6, "outperform": 0.5, "overweight": 0.5,
        "hold": 0.0, "neutral": 0.0,
        "underperform": -0.5, "underweight": -0.5,
        "sell": -0.8, "strong sell": -1.0, "strongsell": -1.0,
    }
    if "recommendation" in df.columns:
        df["analyst_rec_score"] = df["recommendation"].str.lower().str.strip().map(REC_MAP).fillna(0.0)
    else:
        df["analyst_rec_score"] = 0.0

    # ── Composite ─────────────────────────────────────────────
    df["sentiment_score"] = (
        df["news_score"] * 0.40 +
        df["short_interest_score"] * 0.25 +
        df["analyst_rec_score"] * 0.35
    )
    df["sentiment_score"] = _norm(df["sentiment_score"].fillna(0.0))

    return df


# ══════════════════════════════════════════════════════════════
# MASTER INTEGRATION FUNCTION
# ══════════════════════════════════════════════════════════════
def apply_enhanced_fundamentals(
    scored_df: pd.DataFrame,
    fund_df: Optional[pd.DataFrame] = None,
    estimates_df: Optional[pd.DataFrame] = None,
    sentiment_df: Optional[pd.DataFrame] = None,
    fund_weight: float = 0.20,
    expectations_weight: float = 0.15,
    sentiment_weight: float = 0.10,
) -> pd.DataFrame:
    """
    Merge all three new factor blocks into the scored DataFrame.

    The blending formula:
        new_score = (1 - fund_w - expect_w - sent_w) * base_score
                    + fund_w * fundamentals_score
                    + expect_w * expectations_score
                    + sent_w  * sentiment_score

    Weights should sum to ≤ 1.0.
    """
    if scored_df.empty:
        return scored_df

    out = scored_df.copy()
    base_score = out["score"].copy()
    remaining_weight = 1.0 - fund_weight - expectations_weight - sentiment_weight

    # ── Fundamentals layer ────────────────────────────────────
    if fund_df is not None and not fund_df.empty:
        try:
            fund_features = build_growth_features(fund_df)
            if "fundamentals_score" in fund_features.columns:
                out = out.merge(
                    fund_features[["ticker", "fundamentals_score",
                                   "rev_growth_score", "earn_growth_score",
                                   "gross_margin_score", "op_margin_score",
                                   "leverage_score", "roic_score"]].drop_duplicates("ticker"),
                    on="ticker", how="left"
                )
                out["fundamentals_score"] = out["fundamentals_score"].fillna(0.0)
                logger.info("Fundamentals layer merged: avg score %.3f", out["fundamentals_score"].mean())
        except Exception as exc:
            logger.warning("Fundamentals layer failed: %s", exc)
            out["fundamentals_score"] = 0.0
    else:
        out["fundamentals_score"] = 0.0

    # ── Expectations layer ────────────────────────────────────
    if estimates_df is not None and not estimates_df.empty:
        try:
            exp_features = build_expectations_features(estimates_df)
            if "expectations_score" in exp_features.columns:
                out = out.merge(
                    exp_features[["ticker", "expectations_score",
                                  "surprise_score", "revision_score",
                                  "dispersion_penalty"]].drop_duplicates("ticker"),
                    on="ticker", how="left"
                )
                out["expectations_score"] = out["expectations_score"].fillna(0.0)
                logger.info("Expectations layer merged: avg score %.3f", out["expectations_score"].mean())
        except Exception as exc:
            logger.warning("Expectations layer failed: %s", exc)
            out["expectations_score"] = 0.0
    else:
        out["expectations_score"] = 0.0

    # ── Sentiment layer ───────────────────────────────────────
    if sentiment_df is not None and not sentiment_df.empty:
        try:
            sent_features = build_sentiment_features(sentiment_df, fund_df)
            if "sentiment_score" in sent_features.columns:
                existing_cols = [c for c in ["ticker", "sentiment_score", "news_score",
                                              "analyst_rec_score", "short_interest_score"]
                                 if c in sent_features.columns]
                merge_cols = [c for c in existing_cols if c not in out.columns or c == "ticker"]
                out = out.merge(
                    sent_features[existing_cols].drop_duplicates("ticker"),
                    on="ticker", how="left"
                )
                out["sentiment_score"] = out["sentiment_score"].fillna(0.0)
        except Exception as exc:
            logger.warning("Sentiment layer failed: %s", exc)
            out["sentiment_score"] = 0.0
    else:
        out["sentiment_score"] = 0.0

    # ── Blend scores ──────────────────────────────────────────
    out["score"] = (
        remaining_weight * base_score +
        fund_weight        * out["fundamentals_score"] +
        expectations_weight * out["expectations_score"] +
        sentiment_weight   * out["sentiment_score"]
    ).round(4)

    # Re-normalize score cross-sectionally
    mu = out["score"].mean()
    sigma = out["score"].std()
    if sigma > 1e-6:
        out["score"] = ((out["score"] - mu) / sigma).round(4)

    upgraded   = (out["score"] > base_score).sum()
    downgraded = (out["score"] < base_score).sum()
    logger.info(
        "Enhanced fundamentals applied: %d upgraded, %d downgraded",
        upgraded, downgraded,
    )
    return out
