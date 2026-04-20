from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _winsorise(series: pd.Series, clip: float = 0.03) -> pd.Series:
    lo = series.quantile(clip)
    hi = series.quantile(1 - clip)
    return series.clip(lower=lo, upper=hi)


def _zscore_cross_section(series: pd.Series) -> pd.Series:
    mu = series.mean()
    sigma = series.std()
    if sigma < 1e-9:
        return pd.Series(0.0, index=series.index)
    return (series - mu) / sigma


def _family_score(df: pd.DataFrame, cols: list[str], clip: float = 0.03) -> pd.Series:
    available = [c for c in cols if c in df.columns]
    if not available:
        return pd.Series(np.nan, index=df.index)
    zscored = pd.concat(
        [_zscore_cross_section(_winsorise(df[c].astype(float), clip)) for c in available],
        axis=1,
    )
    return zscored.mean(axis=1)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_features(df: pd.DataFrame, winsor_clip: float = 0.03) -> pd.DataFrame:
    """
    Multi-layer factor engineering:
      - Value, Quality, Momentum, Revisions (original)
      - Fundamentals layer (revenue growth, margins, FCF, leverage, ROIC)
      - Expectations layer (earnings surprises, revision velocity, dispersion)
      - Sentiment layer (short interest, analyst rec)
      - Differentiated composite including all layers
    """
    if df is None or df.empty:
        return df

    df = df.copy()

    # column hygiene
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(i) for i in col if i) for col in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    if "ticker" not in df.columns:
        raise ValueError("Missing 'ticker' column")
    if "close" not in df.columns:
        raise ValueError("Missing 'close' column")

    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.sort_values(["ticker", "date"])
    else:
        df = df.sort_values(["ticker"])

    # ------------------------------------------------------------------
    # 1. PRICE-BASED BUILDING BLOCKS
    # ------------------------------------------------------------------
    grp = df.groupby("ticker")["close"]

    df["ret_1d"]  = grp.transform(lambda x: x.pct_change(1))
    df["ret_5d"]  = grp.transform(lambda x: x.pct_change(5))
    df["ret_20d"] = grp.transform(lambda x: x.pct_change(20))
    df["mom_12_1"] = grp.transform(lambda x: x.shift(1).pct_change(11))
    df["mom_6_1"]  = grp.transform(lambda x: x.shift(1).pct_change(5))

    df["vol_20d"] = df.groupby("ticker")["ret_1d"].transform(
        lambda x: x.rolling(20, min_periods=10).std()
    )
    df["low_vol"] = -df["vol_20d"]

    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        df["vol_z"] = df.groupby("ticker")["volume"].transform(
            lambda x: (x - x.rolling(63, min_periods=20).mean())
            / (x.rolling(63, min_periods=20).std() + 1e-9)
        )
        df["dollar_volume"] = df["close"] * df["volume"].fillna(0)
    else:
        df["vol_z"] = 0.0

    # ------------------------------------------------------------------
    # 2. DERIVED FUNDAMENTAL RATIOS
    # ------------------------------------------------------------------
    if "free_cash_flow_ttm" in df.columns and "enterprise_value" in df.columns:
        ev = df["enterprise_value"].replace(0, np.nan)
        df["fcf_yield"] = df["free_cash_flow_ttm"] / ev
    if "ebitda_ttm" in df.columns and "enterprise_value" in df.columns:
        ev = df["enterprise_value"].replace(0, np.nan)
        df["ebitda_ev"] = df["ebitda_ttm"] / ev
    if "book_value" in df.columns and "market_cap" in df.columns:
        mc = df["market_cap"].replace(0, np.nan)
        df["book_to_market"] = df["book_value"] / mc
    if "accruals" in df.columns:
        df["accruals_inv"] = -df["accruals"].astype(float)
    if "eps_ntm" in df.columns and "market_cap" in df.columns:
        mc = df["market_cap"].replace(0, np.nan)
        df["forward_eps_yield"] = df["eps_ntm"] / mc

    # ------------------------------------------------------------------
    # 3. FUNDAMENTALS LAYER FEATURES
    #    Revenue growth, margin trends, FCF quality, leverage, ROIC
    # ------------------------------------------------------------------
    # Revenue growth score
    if "revenue_growth" in df.columns:
        df["rev_growth_z"] = _zscore_cross_section(_winsorise(df["revenue_growth"].astype(float), winsor_clip))
    # Gross margin score
    if "gross_margin" in df.columns:
        df["gross_margin_z"] = _zscore_cross_section(_winsorise(df["gross_margin"].astype(float), winsor_clip))
    # Operating margin score
    if "operating_margin" in df.columns:
        df["op_margin_z"] = _zscore_cross_section(_winsorise(df["operating_margin"].astype(float), winsor_clip))
    # FCF consistency (positive = 1, negative = -1)
    if "free_cashflow" in df.columns:
        df["fcf_quality_z"] = df["free_cashflow"].apply(
            lambda x: 1.0 if pd.notna(x) and x > 0 else (-1.0 if pd.notna(x) else 0.0)
        )
    # Leverage (Net Debt/EBITDA, negated so lower=better)
    if "total_debt" in df.columns and "ebitda" in df.columns:
        ebitda = df["ebitda"].replace(0, np.nan)
        cash_col = df["total_cash"] if "total_cash" in df.columns else pd.Series(0, index=df.index)
        net_debt = df["total_debt"].fillna(0) - cash_col.fillna(0)
        df["leverage_inv_z"] = _zscore_cross_section(_winsorise(-(net_debt / ebitda.abs()), winsor_clip))
    elif "debt_ebitda" in df.columns:
        df["leverage_inv_z"] = _zscore_cross_section(_winsorise(-df["debt_ebitda"].astype(float), winsor_clip))
    # ROIC
    if "roic" in df.columns:
        df["roic_z"] = _zscore_cross_section(_winsorise(df["roic"].astype(float), winsor_clip))
    elif "roe" in df.columns:
        df["roic_z"] = _zscore_cross_section(_winsorise(df["roe"].astype(float), winsor_clip))

    fundamentals_layer_cols = [c for c in [
        "rev_growth_z", "gross_margin_z", "op_margin_z",
        "fcf_quality_z", "leverage_inv_z", "roic_z"
    ] if c in df.columns]
    df["fundamentals_layer_score"] = _family_score(df, fundamentals_layer_cols, winsor_clip) if fundamentals_layer_cols else np.nan

    # ------------------------------------------------------------------
    # 4. EXPECTATIONS / SURPRISE LAYER
    #    Earnings surprise history, revision velocity, estimate dispersion
    # ------------------------------------------------------------------
    if "avg_eps_surprise_4q" in df.columns:
        df["surprise_z"] = _zscore_cross_section(_winsorise(df["avg_eps_surprise_4q"].astype(float), winsor_clip))
    elif "last_eps_surprise" in df.columns:
        df["surprise_z"] = _zscore_cross_section(_winsorise(df["last_eps_surprise"].astype(float), winsor_clip))

    if "eps_revision_proxy" in df.columns:
        df["revision_z"] = _zscore_cross_section(_winsorise(df["eps_revision_proxy"].astype(float), winsor_clip))
    elif "eps_fwd" in df.columns and "eps_ttm" in df.columns:
        eps_chg = (df["eps_fwd"] - df["eps_ttm"]) / df["eps_ttm"].abs().replace(0, np.nan)
        df["revision_z"] = _zscore_cross_section(_winsorise(eps_chg, winsor_clip))
    elif "eps_revision_30d" in df.columns:
        df["revision_z"] = _zscore_cross_section(_winsorise(df["eps_revision_30d"].astype(float), winsor_clip))

    if "estimate_dispersion" in df.columns:
        # High dispersion = penalty (negate)
        df["dispersion_penalty_z"] = _zscore_cross_section(_winsorise(-df["estimate_dispersion"].astype(float), winsor_clip))

    expectations_cols = [c for c in ["surprise_z", "revision_z", "dispersion_penalty_z"] if c in df.columns]
    df["expectations_layer_score"] = _family_score(df, expectations_cols, winsor_clip) if expectations_cols else np.nan

    # ------------------------------------------------------------------
    # 5. SENTIMENT / POSITIONING LAYER
    #    Short interest, analyst rec, news sentiment, options proxy
    # ------------------------------------------------------------------
    if "news_sentiment" in df.columns:
        df["news_z"] = _zscore_cross_section(df["news_sentiment"].fillna(0.0))

    if "short_percent" in df.columns:
        # Extremely high short = contrarian positive; moderate high = bearish
        df["short_interest_z"] = df["short_percent"].apply(
            lambda x: 0.5 if pd.notna(x) and x > 0.25 else
                      -0.5 if pd.notna(x) and x > 0.15 else 0.0
        )

    if "recommendation" in df.columns:
        REC_MAP = {
            "strong buy": 1.0, "strongbuy": 1.0,
            "buy": 0.6, "outperform": 0.5, "overweight": 0.5,
            "hold": 0.0, "neutral": 0.0,
            "underperform": -0.5, "underweight": -0.5,
            "sell": -0.8, "strong sell": -1.0, "strongsell": -1.0,
        }
        df["analyst_rec_z"] = df["recommendation"].str.lower().str.strip().map(REC_MAP).fillna(0.0)

    # Options: call/put ratio proxy (if available)
    if "call_put_ratio" in df.columns:
        df["options_z"] = _zscore_cross_section(_winsorise(df["call_put_ratio"].astype(float), winsor_clip))

    # Insider net buying (if available)
    if "insider_net_buying" in df.columns:
        df["insider_z"] = _zscore_cross_section(_winsorise(df["insider_net_buying"].astype(float), winsor_clip))

    # Institutional ownership change (if available)
    if "inst_ownership_change" in df.columns:
        df["inst_ownership_z"] = _zscore_cross_section(_winsorise(df["inst_ownership_change"].astype(float), winsor_clip))

    sentiment_cols = [c for c in [
        "news_z", "short_interest_z", "analyst_rec_z",
        "options_z", "insider_z", "inst_ownership_z"
    ] if c in df.columns]
    df["sentiment_layer_score"] = _family_score(df, sentiment_cols, winsor_clip) if sentiment_cols else np.nan

    # ------------------------------------------------------------------
    # 6. ORIGINAL FAMILY SCORES
    # ------------------------------------------------------------------
    value_cols = [c for c in ["fcf_yield", "ebitda_ev", "book_to_market"] if c in df.columns]
    df["value_score"] = _family_score(df, value_cols, winsor_clip) if value_cols else np.nan

    quality_cols = [c for c in ["roic", "gross_margin", "accruals_inv"] if c in df.columns]
    df["quality_score"] = _family_score(df, quality_cols, winsor_clip) if quality_cols else np.nan

    momentum_cols = [c for c in ["mom_12_1", "mom_6_1", "low_vol"] if c in df.columns]
    df["momentum_score"] = _family_score(df, momentum_cols, winsor_clip) if momentum_cols else np.nan

    revisions_cols = [c for c in ["eps_revision_30d", "eps_revision_90d", "forward_eps_yield"] if c in df.columns]
    df["revisions_score"] = _family_score(df, revisions_cols, winsor_clip) if revisions_cols else np.nan

    # ------------------------------------------------------------------
    # 7. DIFFERENTIATED COMPOSITE SCORE (all 7 layers)
    # ------------------------------------------------------------------
    # Weights: original 4 families (55%) + fundamentals (20%) + expectations (15%) + sentiment (10%)
    layer_weights = {
        "value_score":               0.12,
        "quality_score":             0.15,
        "momentum_score":            0.15,
        "revisions_score":           0.13,
        "fundamentals_layer_score":  0.20,
        "expectations_layer_score":  0.15,
        "sentiment_layer_score":     0.10,
    }
    score_sum = pd.Series(0.0, index=df.index)
    weight_sum = pd.Series(0.0, index=df.index)
    for col, w in layer_weights.items():
        if col in df.columns and not df[col].isna().all():
            filled = df[col].fillna(0.0)
            score_sum += filled * w
            weight_sum += w
    # Normalize by active weight
    mask = weight_sum > 0
    df["differentiated_score"] = np.nan
    df.loc[mask, "differentiated_score"] = score_sum[mask] / weight_sum[mask]

    # Original 4-family composite (fallback and alias)
    family_cols = [c for c in ["value_score", "quality_score", "momentum_score", "revisions_score"] if c in df.columns]
    if family_cols:
        surviving = df[family_cols].dropna(axis=1, how="all")
        df["composite_score"] = surviving.mean(axis=1) if not surviving.empty else np.nan
    else:
        df["composite_score"] = (
            df.get("mom_20d", pd.Series(0, index=df.index)).fillna(0) * 0.5
            + df.get("ret_5d", pd.Series(0, index=df.index)).fillna(0) * 0.3
            - df.get("vol_20d", pd.Series(0, index=df.index)).fillna(0) * 0.2
        )

    # Use differentiated_score where available, fall back to composite_score
    df["score"] = df["differentiated_score"].fillna(df["composite_score"])

    return df
