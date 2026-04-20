"""
regime_filter.py  ─  UPGRADED REGIME DETECTION + EXPOSURE SCALING
══════════════════════════════════════════════════════════════════
Detects market regime from SPY price data and returns:
  - regime label: "risk_on" | "risk_off" | "bear"
  - exposure scalar: how much to scale gross exposure
  - VIX proxy: realized volatility of SPY

Regimes and their exposure targets:
  risk_on      → 1.00 (full gross exposure)
  risk_off     → 0.70 (reduce longs, tighten shorts)
  bear         → 0.45 (minimal long, max shorts)
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MA_WINDOW       = 200
VOL_WINDOW      = 20
VOL_HIGH_THRESH = 0.025
VOL_MED_THRESH  = 0.015

EXPOSURE_MAP = {
    "risk_on":  1.00,
    "risk_off": 0.70,
    "bear":     0.45,
}


def detect_regime(prices: pd.DataFrame, market_ticker: str = "SPY") -> Tuple[str, float, float]:
    """
    Detect current market regime using SPY trend + realized volatility + 1M momentum.

    Returns
    -------
    regime   : "risk_on" | "risk_off" | "bear"
    exposure : gross exposure scalar
    spy_vol  : 20-day realized vol of SPY (annualised)
    """
    proxy = prices[prices["ticker"] == market_ticker].copy()
    if proxy.empty:
        logger.warning("Regime filter: %s not found — defaulting to risk_on", market_ticker)
        return "risk_on", 1.0, 0.0

    proxy = proxy.sort_values("date").dropna(subset=["close"])
    if len(proxy) < 30:
        return "risk_on", 1.0, 0.0

    close = proxy["close"].values
    current = float(close[-1])

    ma_window = min(MA_WINDOW, len(close))
    ma200 = float(np.mean(close[-ma_window:]))
    trend_ratio = current / ma200 - 1.0

    returns = pd.Series(close).pct_change().dropna()
    vol_20d = float(returns.iloc[-VOL_WINDOW:].std()) if len(returns) >= VOL_WINDOW else float(returns.std())
    spy_vol_annual = vol_20d * np.sqrt(252)

    momentum_1m = (current / float(close[-21]) - 1.0) if len(close) >= 21 else 0.0

    # Classify
    if trend_ratio >= 0.0 and vol_20d <= VOL_HIGH_THRESH:
        regime = "risk_on"
    elif trend_ratio >= -0.05 and vol_20d <= VOL_HIGH_THRESH * 1.5:
        regime = "risk_off"
    elif trend_ratio < -0.05 or vol_20d > VOL_HIGH_THRESH * 1.5:
        regime = "bear"
    else:
        regime = "risk_off"

    # Momentum override
    if momentum_1m < -0.10:
        if regime == "risk_on":
            regime = "risk_off"
        elif regime == "risk_off":
            regime = "bear"

    exposure = EXPOSURE_MAP[regime]

    logger.info(
        "Regime: %s | SPY vs MA200: %+.1f%% | Vol(20d): %.1f%% ann | "
        "Momentum(1M): %+.1f%% | Exposure: %.0f%%",
        regime, trend_ratio * 100, spy_vol_annual * 100,
        momentum_1m * 100, exposure * 100,
    )
    return regime, exposure, spy_vol_annual


def apply_regime_scaling(
    portfolio: pd.DataFrame,
    prices: pd.DataFrame,
    market_ticker: str = "SPY",
) -> Tuple[pd.DataFrame, str, float]:
    """
    Scale portfolio weights by regime exposure factor.
    In bear regime, also shifts the long/short balance toward more shorts.
    """
    if portfolio.empty:
        return portfolio, "risk_on", 1.0

    regime, exposure, spy_vol = detect_regime(prices, market_ticker)

    portfolio = portfolio.copy()

    if exposure < 1.0:
        # Scale longs more aggressively in risk-off / bear
        long_mask  = portfolio["target_weight"] > 0
        short_mask = portfolio["target_weight"] < 0

        if regime == "risk_off":
            # Reduce longs by 30%, keep shorts flat
            portfolio.loc[long_mask,  "target_weight"] *= 0.70
        elif regime == "bear":
            # Reduce longs by 55%, keep shorts or expand slightly
            portfolio.loc[long_mask,  "target_weight"] *= 0.45
            portfolio.loc[short_mask, "target_weight"] *= 1.10  # allow short side to expand slightly

        # Renormalize each side independently
        long_total  = portfolio.loc[long_mask,  "target_weight"].sum()
        short_total = portfolio.loc[short_mask, "target_weight"].sum()

        if long_total  > 0: portfolio.loc[long_mask,  "target_weight"] /= long_total
        if short_total < 0: portfolio.loc[short_mask, "target_weight"] /= abs(short_total)

        # Re-apply gross scalar
        portfolio["target_weight"] *= exposure

        logger.info(
            "Regime scaling applied (%s): gross exposure scaled to %.0f%%",
            regime, exposure * 100,
        )

    portfolio["regime"]           = regime
    portfolio["regime_exposure"]  = exposure
    portfolio["spy_vol_20d"]      = spy_vol

    return portfolio, regime, exposure
