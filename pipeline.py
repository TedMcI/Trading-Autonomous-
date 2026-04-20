from ciq_factor_system.execution.paper_broker import PaperBroker
import os
import pandas as pd

from ..auto_data import load_market_data


# =========================================================
# DAILY PIPELINE (WITH PAPER TRADING ENGINE)
# =========================================================
def run_daily_pipeline(output_dir="./outputs"):
    print("🚀 Running Daily Pipeline (AUTO DATA + PAPER TRADING MODE)")

    # 1. Load market data
    prices = load_market_data()

    if prices is None or prices.empty:
        print("❌ No market data loaded")
        return

    # =====================================================
    # 2. Create synthetic fundamentals (placeholder model)
    # =====================================================
    fundamentals = prices.groupby("ticker").tail(1).copy()

    fundamentals["filing_date"] = fundamentals["date"]
    fundamentals["market_cap"] = 1e9
    fundamentals["enterprise_value"] = 1e9
    fundamentals["sales_ttm"] = 1e8
    fundamentals["ebitda_ttm"] = 1e7
    fundamentals["roic"] = 0.1

    # =====================================================
    # 3. Simple scoring model
    # =====================================================
    fundamentals["score"] = fundamentals["close"].rank(ascending=False)

    # =====================================================
    # 4. Rank stocks
    # =====================================================
    fundamentals["rank"] = fundamentals["score"].rank()

    # =====================================================
    # 5. Build portfolio weights (top N equal weight)
    # =====================================================
    top_n = min(5, len(fundamentals))

    fundamentals["target_weight"] = 0.0

    top = fundamentals.nsmallest(top_n, "rank")
    fundamentals.loc[top.index, "target_weight"] = 1.0 / top_n

    # =====================================================
    # 6. Save signals
    # =====================================================
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "daily_signals.csv")

    fundamentals[[
        "ticker",
        "score",
        "rank",
        "target_weight"
    ]].to_csv(output_path, index=False)

    print(f"✅ Signals saved to: {output_path}")
    print(f"📊 Stocks processed: {len(fundamentals)}")

    # =====================================================
    # 7. EXECUTION LAYER (PAPER TRADING)
    # =====================================================
    try:
        broker = PaperBroker()

        signals = fundamentals[[
            "ticker",
            "score",
            "rank",
            "target_weight"
        ]]

        broker.rebalance(signals)

        print("💼 Paper trading execution completed")

    except Exception as e:
        print(f"⚠️ Execution layer failed: {e}")