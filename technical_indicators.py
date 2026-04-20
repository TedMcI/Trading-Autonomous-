"""
technical_indicators.py
────────────────────────────────────────────────
Adds RSI, MACD, Bollinger Bands, ATR and
Stochastic to the feature dataframe.
Called by build_features() in features.py.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    return 100 - (100 / (1 + rs))


def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = series.ewm(span=fast,   adjust=False).mean()
    ema_slow   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram  = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bollinger(series: pd.Series, period=20, std_dev=2):
    mid   = series.rolling(period, min_periods=10).mean()
    sigma = series.rolling(period, min_periods=10).std()
    upper = mid + std_dev * sigma
    lower = mid - std_dev * sigma
    # %B: 0 = at lower band, 1 = at upper band
    pct_b = (series - lower) / (upper - lower + 1e-9)
    return mid, upper, lower, pct_b


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period=14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def _stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
                k_period=14, d_period=3):
    lowest  = low.rolling(k_period,  min_periods=5).min()
    highest = high.rolling(k_period, min_periods=5).max()
    k = 100 * (close - lowest) / (highest - lowest + 1e-9)
    d = k.rolling(d_period, min_periods=1).mean()
    return k, d


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds technical indicators per ticker.
    Expects columns: ticker, close, date
    Optionally uses: high, low, volume
    """
    if df is None or df.empty:
        return df

    df = df.copy()
    df["close"] = pd.to_numeric(df["close"], errors="coerce")

    has_high   = "high"   in df.columns
    has_low    = "low"    in df.columns
    has_volume = "volume" in df.columns

    # We'll compute per-ticker
    rsi_vals     = pd.Series(np.nan, index=df.index)
    macd_vals    = pd.Series(np.nan, index=df.index)
    macd_sig     = pd.Series(np.nan, index=df.index)
    macd_hist    = pd.Series(np.nan, index=df.index)
    bb_pctb      = pd.Series(np.nan, index=df.index)
    bb_width     = pd.Series(np.nan, index=df.index)
    atr_vals     = pd.Series(np.nan, index=df.index)
    stoch_k      = pd.Series(np.nan, index=df.index)
    stoch_d      = pd.Series(np.nan, index=df.index)
    obv_vals     = pd.Series(np.nan, index=df.index)

    for ticker, grp in df.groupby("ticker"):
        grp = grp.sort_values("date") if "date" in grp.columns else grp
        idx = grp.index
        close = grp["close"]

        # RSI
        rsi_vals.loc[idx] = _rsi(close)

        # MACD
        ml, sl, hl = _macd(close)
        macd_vals.loc[idx] = ml
        macd_sig.loc[idx]  = sl
        macd_hist.loc[idx] = hl

        # Bollinger Bands
        mid, upper, lower, pctb = _bollinger(close)
        bb_pctb.loc[idx]  = pctb
        bb_width.loc[idx] = (upper - lower) / (mid + 1e-9)

        # ATR (needs high/low)
        if has_high and has_low:
            atr_vals.loc[idx] = _atr(grp["high"], grp["low"], close)
            k, d = _stochastic(grp["high"], grp["low"], close)
            stoch_k.loc[idx] = k
            stoch_d.loc[idx] = d

        # OBV (On-Balance Volume)
        if has_volume:
            vol   = pd.to_numeric(grp["volume"], errors="coerce").fillna(0)
            direction = np.sign(close.diff().fillna(0))
            obv_vals.loc[idx] = (direction * vol).cumsum()

    df["rsi_14"]      = rsi_vals
    df["macd"]        = macd_vals
    df["macd_signal"] = macd_sig
    df["macd_hist"]   = macd_hist
    df["bb_pctb"]     = bb_pctb
    df["bb_width"]    = bb_width
    if has_high and has_low:
        df["atr_14"]  = atr_vals
        df["stoch_k"] = stoch_k
        df["stoch_d"] = stoch_d
    if has_volume:
        df["obv"]     = obv_vals

    # ── Technical score (higher = stronger buy signal) ────────
    # RSI: 30-50 range is ideal entry (not overbought)
    rsi_score = df["rsi_14"].apply(lambda x:
        1.0 if 30 <= x <= 50 else
        0.5 if 50 < x <= 65 else
       -0.5 if x > 75 else
       -1.0 if x < 20 else 0.0
        if pd.notna(x) else 0.0
    )

    # MACD histogram: positive = bullish momentum
    macd_score = np.sign(df["macd_hist"].fillna(0))

    # Bollinger %B: near lower band = oversold (potential buy)
    bb_score = df["bb_pctb"].apply(lambda x:
        1.0 if x < 0.2 else
        0.5 if x < 0.4 else
       -0.5 if x > 0.8 else 0.0
        if pd.notna(x) else 0.0
    )

    # Stochastic: oversold (<20) is bullish
    stoch_score = pd.Series(0.0, index=df.index)
    if "stoch_k" in df.columns:
        stoch_score = df["stoch_k"].apply(lambda x:
            1.0 if pd.notna(x) and x < 20 else
           -1.0 if pd.notna(x) and x > 80 else 0.0
        )

    df["technical_score"] = (
        rsi_score  * 0.35 +
        macd_score * 0.30 +
        bb_score   * 0.20 +
        stoch_score * 0.15
    )

    return df
