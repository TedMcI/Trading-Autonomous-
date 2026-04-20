import pandas as pd
import numpy as np
import datetime

def normalize_to_canonical_schema(dataset_name, df):
    """Standardizes CIQ Pro exports and cleans ticker symbols."""
    if df.empty:
        return df

    # 1. Clean column names
    df.columns = [str(c).lower().strip().replace(" ", "_") for c in df.columns]

    # 2. Map S&P specific headers to system headers
    mappings = {
        'net_incom': 'net_income',
        'market_ca': 'market_cap',
        'total_rev_fy0': 'revenue',
        'iq_ebitda_fy0': 'ebitda',
        'sp_ticker': 'ticker',
        'symbol': 'ticker'
    }
    df = df.rename(columns=mappings)

    # 3. CLEAN TICKERS (The "Link" fix)
    if 'ticker' in df.columns:
        # This removes everything after a colon or space (e.g., 'JPM:UN' -> 'JPM')
        df['ticker'] = df['ticker'].astype(str).str.split(':').str[0].str.split(' ').str[0].str.upper().str.strip()

    # 4. FIX DATES (The "Size: 0" fix)
    # If no date exists, we use today so it matches the 'daily' run
    date_cols = ['report_date', 'filing_date', 'date']
    found_date = False
    for col in date_cols:
        if col in df.columns:
            df['date'] = pd.to_datetime(df[col], errors='coerce')
            found_date = True
            break
    
    if not found_date:
        df['date'] = pd.to_datetime(datetime.date.today())

    # 5. Ensure required columns exist for the math
    required = ['ticker', 'revenue', 'ebitda', 'net_income', 'market_cap']
    for col in required:
        if col not in df.columns:
            df[col] = 0.0 # Use 0.0 instead of NaN to avoid alignment drops
            
    return df