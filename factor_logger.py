"""
factor_logger.py
────────────────────────────────────────────────
Logs per-stock factor contributions to a CSV file
so you can see exactly WHY each stock ranked where it did.

Output: outputs/factor_contributions.csv
"""
from __future__ import annotations

import logging
import os
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)

FACTOR_COLS = [
    # Core factor families
    ("value_score",             "Value"),
    ("quality_score",           "Quality"),
    ("momentum_score",          "Momentum"),
    ("revisions_score",         "Revisions"),
    # New layers
    ("fundamentals_score",      "Fundamentals"),
    ("expectations_score",      "Expectations"),
    ("sentiment_score",         "Sentiment"),
    ("overlay_score",           "FundOverlay"),
    ("news_sentiment",          "News"),
    ("technical_score",         "Technical"),
    ("pead_score",              "PEAD"),
    # Final
    ("composite_score",         "Composite"),
    ("score",                   "FinalScore"),
    ("target_weight",           "Weight"),
    # Fundamentals detail
    ("forward_pe",              "FwdPE"),
    ("peg_ratio",               "PEG"),
    ("ev_ebitda",               "EV_EBITDA"),
    ("revenue_growth",          "RevGrowth%"),
    ("eps_growth",              "EPSGrowth%"),
    ("upside_pct",              "Upside%"),
    ("recommendation",          "AnalystRec"),
    ("debt_ebitda",             "DebtEBITDA"),
    ("beta",                    "Beta"),
    # Technicals detail
    ("rsi_14",                  "RSI"),
    ("macd_hist",               "MACD_Hist"),
    ("bb_pctb",                 "BB_%B"),
    # AI
    ("ai_decision",             "AI_Decision"),
    ("ai_confidence",           "AI_Conf"),
    # Meta
    ("sector",                  "Sector"),
    ("close",                   "Price"),
    ("regime",                  "Regime"),
]


def log_factor_contributions(
    portfolio: pd.DataFrame,
    output_dir: str = "./outputs",
    regime: str = "unknown",
    top_n: int = 50,
) -> None:
    """
    Save detailed factor breakdown for top N stocks to CSV.
    """
    if portfolio.empty:
        return

    os.makedirs(output_dir, exist_ok=True)

    df = portfolio.copy()
    df["run_date"] = datetime.today().strftime("%Y-%m-%d")
    df["regime"]   = df.get("regime", regime)

    # Build output columns
    out_cols = ["run_date", "ticker"]
    for col, _ in FACTOR_COLS:
        if col in df.columns:
            out_cols.append(col)

    top = df.nlargest(top_n, "score")[out_cols].reset_index(drop=True)
    top.index = top.index + 1
    top.index.name = "rank"

    path = os.path.join(output_dir, "factor_contributions.csv")
    top.to_csv(path)

    # Also append to a rolling history file
    history_path = os.path.join(output_dir, "factor_history.csv")
    top["rank"] = top.index
    top.to_csv(history_path, mode="a", header=not os.path.exists(history_path), index=False)

    logger.info("Factor contributions saved → %s (%d stocks)", path, len(top))


def log_regime_state(
    regime: str,
    exposure: float,
    spy_vol: float,
    output_dir: str = "./outputs",
) -> None:
    """Append daily regime state to a log file."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "regime_log.csv")
    row = pd.DataFrame([{
        "date":     datetime.today().strftime("%Y-%m-%d"),
        "regime":   regime,
        "exposure": round(exposure, 3),
        "spy_vol":  round(spy_vol, 4),
    }])
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    logger.info("Regime logged: %s | exposure=%.0f%% | vol=%.1f%%",
                regime, exposure * 100, spy_vol * 100)
