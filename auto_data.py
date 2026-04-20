import yfinance as yf
import pandas as pd
import urllib.request
import logging
import warnings

# Silence noisy libraries
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("peewee").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")


def get_sp500_tickers():
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"}
        req = urllib.request.Request(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers=headers
        )
        response = urllib.request.urlopen(req)
        html = response.read()
        table = pd.read_html(html)[0]
        tickers = [t.replace(".", "-") for t in table["Symbol"].tolist()]
        print(f"✅ Loaded {len(tickers)} S&P 500 tickers from Wikipedia")
        return tickers
    except Exception as e:
        print(f"⚠️ Wikipedia fetch failed ({e}), using fallback list")
        return [
            "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "GOOGL",
            "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA", "HD",
            "CVX", "MRK", "ABBV", "PEP", "KO", "AVGO", "COST",
            "WMT", "BAC", "MCD", "CRM", "ACN", "LIN", "TMO", "CSCO"
        ]


def load_market_data(period="1y"):
    """
    Bulk download all S&P 500 stocks at once.
    Much faster than one-by-one — downloads all in a single API call.
    """
    tickers = get_sp500_tickers()

    print(f"⏳ Bulk downloading {len(tickers)} stocks (this takes ~15 seconds)...")

    try:
        raw = yf.download(
            tickers,
            period=period,
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True
        )
    except Exception as e:
        print(f"❌ Bulk download failed: {e}")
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

            close_col = next((c for c in df.columns if "close" in c), None)
            if not close_col:
                failed += 1
                continue

            df["close"] = pd.to_numeric(df[close_col], errors="coerce")

            if "volume" in df.columns:
                df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

            df = df.dropna(subset=["close"])
            if df.empty:
                failed += 1
                continue

            df["ticker"] = t
            all_data.append(df[["date", "ticker", "close", "volume"] if "volume" in df.columns else ["date", "ticker", "close"]])

        except Exception:
            failed += 1
            continue

    print(f"✅ Loaded {len(all_data)} stocks ({failed} failed/skipped)")

    if not all_data:
        return pd.DataFrame()

    return pd.concat(all_data, ignore_index=True).dropna(subset=["close"])
