from __future__ import annotations

import numpy as np
import pandas as pd


def smooth_regimes(regime_series: pd.Series, window: int) -> pd.Series:
    if regime_series.empty or window <= 1:
        return regime_series
    smoothed = []
    values = regime_series.tolist()
    for idx in range(len(values)):
        start = max(0, idx - window + 1)
        history = values[start: idx + 1]
        counts = pd.Series(history).value_counts()
        if counts.empty:
            smoothed.append(values[idx])
            continue
        winner = counts.index[0]
        if len(counts) > 1 and counts.iloc[0] == counts.iloc[1]:
            winner = smoothed[-1] if smoothed else values[idx]
        smoothed.append(winner)
    return pd.Series(smoothed, index=regime_series.index)


def classify_market_regime(
    prices: pd.DataFrame,
    market_ticker: str,
    rebalance_frequency: str = "M",
    smoothing_periods: int = 3,
) -> pd.DataFrame:
    proxy = prices[prices["ticker"] == market_ticker].sort_values("date").copy()
    if proxy.empty:
        return pd.DataFrame(columns=["rebalance_date", "regime"])
    proxy = (
        proxy.set_index("date")
        .resample(rebalance_frequency)
        .last()
        .dropna(subset=["price"])
        .reset_index()
        .rename(columns={"date": "rebalance_date"})
    )
    proxy["ret_1p"] = proxy["price"].pct_change()
    proxy["trend_10p"] = proxy["price"] / proxy["price"].rolling(10).mean() - 1
    proxy["vol_6p"] = proxy["ret_1p"].rolling(6).std()
    proxy["regime"] = np.where(
        (proxy["trend_10p"] >= 0) & (proxy["vol_6p"] <= proxy["vol_6p"].median()),
        "bull_stable",
        np.where(
            proxy["trend_10p"] >= 0,
            "bull_volatile",
            "bear",
        ),
    )
    proxy["raw_regime"] = proxy["regime"]
    proxy["regime"] = smooth_regimes(proxy["regime"], smoothing_periods)
    proxy["regime_changed"] = proxy["regime"] != proxy["regime"].shift(1)
    return proxy[["rebalance_date", "raw_regime", "regime", "regime_changed"]]


def regime_base_weights() -> dict[str, dict[str, float]]:
    """
    Factor weights per regime — now includes the three new layers.
    fundamentals_layer_score, expectations_layer_score, sentiment_layer_score
    are included alongside the original four families.
    """
    return {
        "bull_stable": {
            # Trend environment: reward momentum & growth
            "value_score":               0.10,
            "quality_score":             0.15,
            "momentum_score":            0.25,
            "revisions_score":           0.15,
            "differentiated_score":      0.10,
            "fundamentals_layer_score":  0.15,
            "expectations_layer_score":  0.10,
            "sentiment_layer_score":     0.00,
        },
        "bull_volatile": {
            # Risk-on but noisy: quality & expectations matter more
            "value_score":               0.12,
            "quality_score":             0.20,
            "momentum_score":            0.18,
            "revisions_score":           0.15,
            "differentiated_score":      0.08,
            "fundamentals_layer_score":  0.15,
            "expectations_layer_score":  0.12,
            "sentiment_layer_score":     0.00,
        },
        "bear": {
            # Defensive: quality, value, fundamentals dominate; cut momentum
            "value_score":               0.18,
            "quality_score":             0.25,
            "momentum_score":            0.05,
            "revisions_score":           0.12,
            "differentiated_score":      0.10,
            "fundamentals_layer_score":  0.20,
            "expectations_layer_score":  0.10,
            "sentiment_layer_score":     0.00,
        },
    }
