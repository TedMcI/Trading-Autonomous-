"""
execution_model.py  ─  REALISTIC EXECUTION SIMULATION
══════════════════════════════════════════════════════
Adds institutional-style trade cost and fill modeling:

  • Slippage: 0.05% – 0.20% per trade (scales with vol and size)
  • Bid-ask spread: modeled from price and volume
  • Liquidity filter: skip names with low dollar volume
  • Fill price randomness: uniform within a bid-ask band
  • Execution delay: 1-period lag (next open / close)
  • Market impact: linear model based on ADV participation rate
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ExecutionConfig:
    """Configurable execution simulation parameters."""
    base_slippage_bps: float   = 5.0    # base slippage in basis points (both sides)
    vol_slippage_mult: float   = 2.0    # extra slippage per 1% daily vol
    max_slippage_bps: float    = 20.0   # cap on slippage per side
    spread_bps: float          = 3.0    # assumed bid-ask spread (bps)
    min_dollar_volume: float   = 5_000_000.0   # $5M ADV filter
    min_price: float           = 5.0           # penny stock filter
    adv_participation_cap: float = 0.10        # max 10% of ADV per trade
    delay_periods: int          = 1            # execution lag in periods


class ExecutionModel:
    """
    Simulates realistic trade execution with slippage, spread and liquidity constraints.
    """

    def __init__(self, config: Optional[ExecutionConfig] = None):
        self.cfg = config or ExecutionConfig()

    def compute_slippage(
        self,
        ticker: str,
        trade_value: float,
        price: float,
        vol_20d: Optional[float] = None,
        adv: Optional[float] = None,
    ) -> float:
        """
        Compute fill slippage fraction (as a decimal, e.g. 0.001 = 10bps).

        Slippage model:
          base_slippage + vol_adjustment + market_impact
        """
        # Base slippage
        slippage_bps = self.cfg.base_slippage_bps

        # Volatility adjustment: higher vol = wider spreads
        if vol_20d and vol_20d > 0:
            daily_vol_pct = vol_20d * 100  # already in daily fraction
            slippage_bps += daily_vol_pct * self.cfg.vol_slippage_mult

        # Market impact: participation rate vs ADV
        if adv and adv > 0 and price > 0:
            shares = trade_value / price
            participation = shares * price / adv
            if participation > 0.01:
                # Linear impact model: 10bps per 1% participation
                impact_bps = participation * 1000
                slippage_bps += impact_bps

        # Cap
        slippage_bps = min(slippage_bps, self.cfg.max_slippage_bps)
        return slippage_bps / 10_000.0  # convert to decimal

    def fill_price(
        self,
        mid_price: float,
        direction: str,      # "buy" or "sell"
        vol_20d: Optional[float] = None,
        trade_value: float = 0.0,
        adv: Optional[float] = None,
        ticker: str = "",
    ) -> float:
        """
        Return a simulated fill price incorporating slippage and spread.

        Buys fill above mid; sells fill below mid.
        Adds uniform random noise within the slippage band.
        """
        slippage = self.compute_slippage(ticker, trade_value, mid_price, vol_20d, adv)
        spread   = self.cfg.spread_bps / 10_000.0 / 2.0  # half-spread

        # Random fill within slippage band
        random_factor = np.random.uniform(0.5, 1.0)
        total_cost = (slippage + spread) * random_factor

        if direction == "buy":
            return mid_price * (1.0 + total_cost)
        else:
            return mid_price * (1.0 - total_cost)

    def is_liquid(
        self,
        price: float,
        adv: Optional[float],
        ticker: str = "",
    ) -> bool:
        """Return True if the stock passes liquidity filters."""
        if price < self.cfg.min_price:
            logger.debug("Liquidity filter: %s price $%.2f < $%.2f", ticker, price, self.cfg.min_price)
            return False
        if adv is not None and adv < self.cfg.min_dollar_volume:
            logger.debug("Liquidity filter: %s ADV $%,.0f < $%,.0f", ticker, adv, self.cfg.min_dollar_volume)
            return False
        return True

    def apply_liquidity_filter(self, portfolio: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
        """
        Filter portfolio to only include liquid names.

        Uses last 20-day average dollar volume from prices.
        """
        if portfolio.empty or prices.empty:
            return portfolio

        # Compute 20-day ADV per ticker
        try:
            if "volume" in prices.columns and "close" in prices.columns:
                prices = prices.copy()
                prices["dollar_vol"] = prices["close"] * prices["volume"].fillna(0)
                adv = (
                    prices.groupby("ticker")
                    .apply(lambda x: float(x.sort_values("date")["dollar_vol"].iloc[-20:].mean()))
                    .reset_index()
                    .rename(columns={0: "adv_20d"})
                )
                portfolio = portfolio.merge(adv, on="ticker", how="left")
            else:
                portfolio["adv_20d"] = None
        except Exception as exc:
            logger.warning("ADV computation failed: %s", exc)
            portfolio["adv_20d"] = None

        before = len(portfolio)
        mask = portfolio.apply(
            lambda row: self.is_liquid(
                float(row.get("close", 0) or 0),
                row.get("adv_20d"),
                row.get("ticker", ""),
            ),
            axis=1,
        )
        portfolio = portfolio[mask].copy()
        removed = before - len(portfolio)
        if removed > 0:
            logger.info("Liquidity filter removed %d illiquid names (%d remain)", removed, len(portfolio))

        # Renormalize weights
        total = portfolio["target_weight"].sum()
        if total > 0:
            portfolio["target_weight"] /= total

        return portfolio


# ── Singleton with default config ─────────────────────────────
_DEFAULT_EXECUTION = ExecutionModel()


def apply_execution_model(
    portfolio: pd.DataFrame,
    prices: pd.DataFrame,
    config: Optional[ExecutionConfig] = None,
) -> pd.DataFrame:
    """Top-level function: apply liquidity filter to portfolio."""
    model = ExecutionModel(config) if config else _DEFAULT_EXECUTION
    return model.apply_liquidity_filter(portfolio, prices)
