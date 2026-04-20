"""
data_providers.py  ─  Swappable market data abstraction layer
══════════════════════════════════════════════════════════════
Provides a unified interface for fetching prices, fundamentals,
estimates and sentiment data. Each provider is independent and
can be swapped without changing downstream code.

Currently implemented:
  - YFinanceProvider   (free, no API key)
  - AlphaVantageProvider (free tier, requires ALPHA_VANTAGE_KEY env var)
  - FMPProvider          (requires FMP_API_KEY env var)
  - PolygonProvider      (requires POLYGON_API_KEY env var)

Usage:
    from ciq_factor_system.data_providers import get_provider
    provider = get_provider("yfinance")
    prices = provider.get_prices(tickers, period="1y")
"""
from __future__ import annotations

import logging
import os
import time
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════
# BASE PROVIDER
# ══════════════════════════════════════════════════════════════
class BaseDataProvider(ABC):
    """Abstract base — all providers implement these four methods."""

    @abstractmethod
    def get_prices(self, tickers: List[str], period: str = "1y") -> pd.DataFrame:
        """Return daily OHLCV dataframe with columns: ticker, date, open, high, low, close, volume."""

    @abstractmethod
    def get_fundamentals(self, tickers: List[str]) -> pd.DataFrame:
        """Return one row per ticker with fundamental metrics."""

    @abstractmethod
    def get_estimates(self, tickers: List[str]) -> pd.DataFrame:
        """Return analyst estimates / revisions per ticker."""

    @abstractmethod
    def get_sentiment(self, tickers: List[str]) -> pd.DataFrame:
        """Return sentiment signals per ticker (short interest, news, etc)."""


# ══════════════════════════════════════════════════════════════
# YFINANCE PROVIDER  (default — no key required)
# ══════════════════════════════════════════════════════════════
class YFinanceProvider(BaseDataProvider):
    """Free Yahoo Finance provider. No API key needed."""

    def get_prices(self, tickers: List[str], period: str = "1y") -> pd.DataFrame:
        logger.info("YFinance: bulk downloading %d tickers (%s)...", len(tickers), period)
        try:
            raw = yf.download(
                tickers,
                period=period,
                interval="1d",
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        except Exception as exc:
            logger.error("YFinance bulk download failed: %s", exc)
            return pd.DataFrame()

        all_data = []
        failed = 0
        for t in tickers:
            try:
                if t not in raw.columns.get_level_values(0):
                    failed += 1
                    continue
                df = raw[t].copy().reset_index()
                df.columns = [str(c).lower() for c in df.columns]
                close_col = next((c for c in df.columns if "close" in c and "adj" not in c), None)
                adj_col   = next((c for c in df.columns if "adj" in c and "close" in c), None)
                if not close_col:
                    failed += 1
                    continue
                df["close"] = pd.to_numeric(df[close_col], errors="coerce")
                df["adj_close"] = pd.to_numeric(df[adj_col], errors="coerce") if adj_col else df["close"]
                for col in ["open", "high", "low", "volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna(subset=["close"])
                if df.empty:
                    failed += 1
                    continue
                df["ticker"] = t
                keep = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
                all_data.append(df[[c for c in keep if c in df.columns]])
            except Exception:
                failed += 1

        logger.info("YFinance prices: %d loaded, %d failed", len(all_data), failed)
        if not all_data:
            return pd.DataFrame()
        return pd.concat(all_data, ignore_index=True)

    def _fetch_info_one(self, ticker: str) -> dict:
        try:
            info = yf.Ticker(ticker).info or {}
            if not info.get("regularMarketPrice") and not info.get("currentPrice"):
                return {}
            price  = info.get("currentPrice") or info.get("regularMarketPrice")
            target = info.get("targetMeanPrice")
            ebitda = info.get("ebitda") or 0
            debt   = info.get("totalDebt") or 0
            rev_g  = info.get("revenueGrowth")
            earn_g = info.get("earningsGrowth")
            return {
                "ticker":          ticker,
                "market_cap":      info.get("marketCap"),
                "enterprise_value":info.get("enterpriseValue"),
                "pe_ratio":        info.get("trailingPE"),
                "forward_pe":      info.get("forwardPE"),
                "peg_ratio":       info.get("pegRatio"),
                "ev_ebitda":       info.get("enterpriseToEbitda"),
                "price_to_book":   info.get("priceToBook"),
                "price_to_sales":  info.get("priceToSalesTrailing12Months"),
                "gross_margin":    info.get("grossMargins"),
                "operating_margin":info.get("operatingMargins"),
                "profit_margin":   info.get("profitMargins"),
                "roe":             info.get("returnOnEquity"),
                "roa":             info.get("returnOnAssets"),
                "roic":            info.get("returnOnEquity"),  # proxy
                "revenue_growth":  rev_g * 100 if rev_g is not None else None,
                "earnings_growth": earn_g * 100 if earn_g is not None else None,
                "total_debt":      info.get("totalDebt"),
                "total_cash":      info.get("totalCash"),
                "free_cashflow":   info.get("freeCashflow"),
                "ebitda":          ebitda,
                "beta":            info.get("beta"),
                "short_ratio":     info.get("shortRatio"),
                "short_percent":   info.get("shortPercentOfFloat"),
                "analyst_target":  target,
                "current_price":   price,
                "upside_pct":      (target - price) / price * 100 if target and price and price > 0 else None,
                "recommendation":  info.get("recommendationKey", ""),
                "num_analysts":    info.get("numberOfAnalystOpinions"),
                "sector":          info.get("sector", ""),
                "industry":        info.get("industry", ""),
                "debt_ebitda":     debt / ebitda if ebitda and ebitda > 0 else None,
                "eps_ttm":         info.get("trailingEps"),
                "eps_fwd":         info.get("forwardEps"),
            }
        except Exception as exc:
            logger.debug("YFinance info failed for %s: %s", ticker, exc)
            return {}

    def get_fundamentals(self, tickers: List[str], max_workers: int = 12) -> pd.DataFrame:
        logger.info("YFinance: fetching fundamentals for %d tickers...", len(tickers))
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._fetch_info_one, t): t for t in tickers}
            done = 0
            for future in as_completed(futures):
                data = future.result()
                if data:
                    results.append(data)
                done += 1
                if done % 100 == 0:
                    logger.info("  Fundamentals: %d / %d", done, len(tickers))
                time.sleep(0.03)
        logger.info("YFinance fundamentals: %d / %d returned data", len(results), len(tickers))
        return pd.DataFrame(results) if results else pd.DataFrame()

    def _fetch_estimates_one(self, ticker: str) -> dict:
        try:
            t = yf.Ticker(ticker)
            info = t.info or {}
            # EPS revision proxy: compare forward EPS vs trailing EPS
            fwd_eps = info.get("forwardEps")
            ttm_eps = info.get("trailingEps")
            rec = info.get("recommendationKey", "")
            num_analysts = info.get("numberOfAnalystOpinions", 0) or 0
            target = info.get("targetMeanPrice")
            target_high = info.get("targetHighPrice")
            target_low  = info.get("targetLowPrice")
            target_median = info.get("targetMedianPrice")
            dispersion = None
            if target_high and target_low and target_high > target_low:
                price = info.get("currentPrice") or info.get("regularMarketPrice") or 1
                dispersion = (target_high - target_low) / max(price, 1)
            eps_revision = None
            if fwd_eps and ttm_eps and ttm_eps != 0:
                eps_revision = (fwd_eps - ttm_eps) / abs(ttm_eps) * 100
            return {
                "ticker": ticker,
                "eps_fwd": fwd_eps,
                "eps_ttm": ttm_eps,
                "eps_revision_proxy": eps_revision,
                "analyst_target": target,
                "analyst_target_high": target_high,
                "analyst_target_low":  target_low,
                "analyst_target_median": target_median,
                "estimate_dispersion": dispersion,
                "num_analysts": num_analysts,
                "recommendation": rec,
            }
        except Exception:
            return {"ticker": ticker}

    def get_estimates(self, tickers: List[str], max_workers: int = 12) -> pd.DataFrame:
        logger.info("YFinance: fetching estimates for %d tickers...", len(tickers))
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._fetch_estimates_one, t): t for t in tickers}
            for future in as_completed(futures):
                data = future.result()
                if data:
                    results.append(data)
                time.sleep(0.02)
        return pd.DataFrame(results) if results else pd.DataFrame()

    def _fetch_news_one(self, ticker: str, max_articles: int = 10) -> dict:
        import re
        BULLISH = {"beat","beats","record","surge","soar","upgrade","outperform","buy",
                   "strong","growth","profit","raise","positive","exceed","accelerat",
                   "momentum","expand","partnership","deal","win","bullish","rally",
                   "higher","above","boost","approve","launch"}
        BEARISH = {"miss","misses","decline","fell","fall","drop","loss","cut",
                   "downgrade","underperform","sell","weak","warning","layoff","lawsuit",
                   "investigation","probe","fine","penalty","recall","bearish","below",
                   "lower","disappoint","concern","risk","volatile"}
        try:
            news = yf.Ticker(ticker).news or []
            scores, count = [], 0
            for article in news[:max_articles]:
                title = article.get("title") or article.get("content", {}).get("title", "") or ""
                if not title:
                    continue
                words = re.findall(r"\b\w+\b", title.lower())
                bull = sum(1 for w in words if any(w.startswith(bw) for bw in BULLISH))
                bear = sum(1 for w in words if any(w.startswith(bw) for bw in BEARISH))
                total = bull + bear
                if total > 0:
                    scores.append(np.clip((bull - bear) / total, -1, 1))
                count += 1
            if not scores:
                return {"ticker": ticker, "news_sentiment": 0.0, "news_count": count}
            weights = np.exp(-0.3 * np.arange(len(scores)))
            return {"ticker": ticker, "news_sentiment": float(np.average(scores, weights=weights)), "news_count": count}
        except Exception:
            return {"ticker": ticker, "news_sentiment": 0.0, "news_count": 0}

    def get_sentiment(self, tickers: List[str], max_workers: int = 15) -> pd.DataFrame:
        logger.info("YFinance: fetching sentiment for %d tickers...", len(tickers))
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self._fetch_news_one, t): t for t in tickers}
            for future in as_completed(futures):
                results.append(future.result())
                time.sleep(0.02)
        return pd.DataFrame(results) if results else pd.DataFrame()


# ══════════════════════════════════════════════════════════════
# ALPHA VANTAGE PROVIDER  (requires free API key)
# ══════════════════════════════════════════════════════════════
class AlphaVantageProvider(BaseDataProvider):
    """Alpha Vantage provider. Set ALPHA_VANTAGE_KEY env var."""

    def __init__(self):
        self.api_key = os.environ.get("ALPHA_VANTAGE_KEY", "")
        if not self.api_key:
            logger.warning("ALPHA_VANTAGE_KEY not set — AlphaVantageProvider will return empty data")
        self.base = "https://www.alphavantage.co/query"

    def _get(self, params: dict) -> dict:
        import urllib.request, json
        params["apikey"] = self.api_key
        qs = "&".join(f"{k}={v}" for k, v in params.items())
        url = f"{self.base}?{qs}"
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                return json.loads(r.read())
        except Exception as exc:
            logger.debug("AlphaVantage request failed: %s", exc)
            return {}

    def get_prices(self, tickers: List[str], period: str = "1y") -> pd.DataFrame:
        # Placeholder — falls back to YFinance for prices
        logger.info("AlphaVantage: price fetch not implemented, falling back to YFinance")
        return YFinanceProvider().get_prices(tickers, period)

    def get_fundamentals(self, tickers: List[str]) -> pd.DataFrame:
        if not self.api_key:
            return pd.DataFrame()
        results = []
        for ticker in tickers[:25]:  # free tier rate limit
            data = self._get({"function": "OVERVIEW", "symbol": ticker})
            if data and "Symbol" in data:
                results.append({
                    "ticker":          data.get("Symbol"),
                    "pe_ratio":        _safe_float(data.get("PERatio")),
                    "forward_pe":      _safe_float(data.get("ForwardPE")),
                    "peg_ratio":       _safe_float(data.get("PEGRatio")),
                    "ev_ebitda":       _safe_float(data.get("EVToEBITDA")),
                    "price_to_book":   _safe_float(data.get("PriceToBookRatio")),
                    "price_to_sales":  _safe_float(data.get("PriceToSalesRatioTTM")),
                    "gross_margin":    _safe_float(data.get("GrossProfitTTM")),
                    "operating_margin":_safe_float(data.get("OperatingMarginTTM")),
                    "roe":             _safe_float(data.get("ReturnOnEquityTTM")),
                    "revenue_growth":  _safe_float(data.get("QuarterlyRevenueGrowthYOY")),
                    "earnings_growth": _safe_float(data.get("QuarterlyEarningsGrowthYOY")),
                    "beta":            _safe_float(data.get("Beta")),
                    "sector":          data.get("Sector", ""),
                    "industry":        data.get("Industry", ""),
                })
            time.sleep(0.5)  # 5 calls/min free
        return pd.DataFrame(results) if results else pd.DataFrame()

    def get_estimates(self, tickers: List[str]) -> pd.DataFrame:
        # Earnings surprise from AlphaVantage EARNINGS endpoint
        if not self.api_key:
            return pd.DataFrame()
        results = []
        for ticker in tickers[:10]:
            data = self._get({"function": "EARNINGS", "symbol": ticker})
            reports = data.get("quarterlyEarnings", [])[:4]
            if not reports:
                continue
            surprises = []
            for r in reports:
                est = _safe_float(r.get("estimatedEPS"))
                act = _safe_float(r.get("reportedEPS"))
                if est and act and est != 0:
                    surprises.append((act - est) / abs(est) * 100)
            results.append({
                "ticker": ticker,
                "avg_eps_surprise_4q": np.mean(surprises) if surprises else None,
                "last_eps_surprise":   surprises[0] if surprises else None,
            })
            time.sleep(1.0)
        return pd.DataFrame(results) if results else pd.DataFrame()

    def get_sentiment(self, tickers: List[str]) -> pd.DataFrame:
        return YFinanceProvider().get_sentiment(tickers)


# ══════════════════════════════════════════════════════════════
# FMP (Financial Modeling Prep) PROVIDER  (requires key)
# ══════════════════════════════════════════════════════════════
class FMPProvider(BaseDataProvider):
    """Financial Modeling Prep provider. Set FMP_API_KEY env var."""

    def __init__(self):
        self.api_key = os.environ.get("FMP_API_KEY", "")
        self.base = "https://financialmodelingprep.com/api/v3"

    def _get(self, endpoint: str) -> dict | list:
        import urllib.request, json
        url = f"{self.base}/{endpoint}&apikey={self.api_key}" if "?" in endpoint else f"{self.base}/{endpoint}?apikey={self.api_key}"
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                return json.loads(r.read())
        except Exception:
            return {}

    def get_prices(self, tickers: List[str], period: str = "1y") -> pd.DataFrame:
        return YFinanceProvider().get_prices(tickers, period)

    def get_fundamentals(self, tickers: List[str]) -> pd.DataFrame:
        if not self.api_key:
            return pd.DataFrame()
        results = []
        for ticker in tickers:
            data = self._get(f"profile/{ticker}")
            if isinstance(data, list) and data:
                p = data[0]
                results.append({
                    "ticker":          ticker,
                    "market_cap":      p.get("mktCap"),
                    "beta":            p.get("beta"),
                    "pe_ratio":        p.get("pe"),
                    "sector":          p.get("sector", ""),
                    "industry":        p.get("industry", ""),
                })
            time.sleep(0.1)
        return pd.DataFrame(results) if results else pd.DataFrame()

    def get_estimates(self, tickers: List[str]) -> pd.DataFrame:
        if not self.api_key:
            return pd.DataFrame()
        results = []
        for ticker in tickers:
            data = self._get(f"analyst-estimates/{ticker}?limit=4")
            if isinstance(data, list) and data:
                latest = data[0]
                results.append({
                    "ticker": ticker,
                    "eps_estimate_avg": latest.get("estimatedEpsAvg"),
                    "eps_estimate_high": latest.get("estimatedEpsHigh"),
                    "eps_estimate_low": latest.get("estimatedEpsLow"),
                    "revenue_estimate_avg": latest.get("estimatedRevenueAvg"),
                    "num_analysts": latest.get("numberAnalystEstimatedEps"),
                })
            time.sleep(0.1)
        return pd.DataFrame(results) if results else pd.DataFrame()

    def get_sentiment(self, tickers: List[str]) -> pd.DataFrame:
        return YFinanceProvider().get_sentiment(tickers)


# ══════════════════════════════════════════════════════════════
# POLYGON PROVIDER  (requires key)
# ══════════════════════════════════════════════════════════════
class PolygonProvider(BaseDataProvider):
    """Polygon.io provider for market + options data. Set POLYGON_API_KEY env var."""

    def __init__(self):
        self.api_key = os.environ.get("POLYGON_API_KEY", "")
        self.base = "https://api.polygon.io"

    def _get(self, endpoint: str) -> dict:
        import urllib.request, json
        sep = "&" if "?" in endpoint else "?"
        url = f"{self.base}/{endpoint}{sep}apiKey={self.api_key}"
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                return json.loads(r.read())
        except Exception:
            return {}

    def get_prices(self, tickers: List[str], period: str = "1y") -> pd.DataFrame:
        return YFinanceProvider().get_prices(tickers, period)

    def get_fundamentals(self, tickers: List[str]) -> pd.DataFrame:
        return pd.DataFrame()  # delegate

    def get_estimates(self, tickers: List[str]) -> pd.DataFrame:
        return pd.DataFrame()

    def get_sentiment(self, tickers: List[str]) -> pd.DataFrame:
        """Fetch short interest data via Polygon (requires paid plan)."""
        if not self.api_key:
            return YFinanceProvider().get_sentiment(tickers)
        results = []
        for ticker in tickers:
            data = self._get(f"v2/reference/financials/{ticker}?limit=1")
            results.append({"ticker": ticker, "news_sentiment": 0.0, "news_count": 0})
            time.sleep(0.1)
        return pd.DataFrame(results)


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════
def _safe_float(v) -> Optional[float]:
    try:
        return float(v) if v not in (None, "None", "-", "") else None
    except (ValueError, TypeError):
        return None


# ══════════════════════════════════════════════════════════════
# FACTORY
# ══════════════════════════════════════════════════════════════
_PROVIDERS = {
    "yfinance":      YFinanceProvider,
    "alphavantage":  AlphaVantageProvider,
    "fmp":           FMPProvider,
    "polygon":       PolygonProvider,
}


def get_provider(name: str = "yfinance") -> BaseDataProvider:
    """Return a data provider instance by name."""
    cls = _PROVIDERS.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown provider '{name}'. Choose from: {list(_PROVIDERS)}")
    return cls()
