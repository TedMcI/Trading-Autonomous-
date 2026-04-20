"""
reset_paper_trading.py
──────────────────────
Wipes all previous paper trading state and starts fresh
with $100,000. Run this once before your weekly challenge.

Usage:
    python reset_paper_trading.py
"""
import json
import os
import shutil
from datetime import datetime

OUTPUT_DIR = "./outputs"
TRADES_DIR = os.path.join(OUTPUT_DIR, "trades")
STATE_PATH = os.path.join(TRADES_DIR, "broker_state.json")
EQUITY_PATH = os.path.join(OUTPUT_DIR, "equity_curve.csv")
TRADE_LOG   = os.path.join(TRADES_DIR, "trade_log.csv")

STARTING_CAPITAL = 100_000.0

def reset():
    print("=" * 50)
    print("  PAPER TRADING RESET")
    print("=" * 50)

    # Archive old state if it exists
    if os.path.exists(STATE_PATH):
        archive_path = STATE_PATH.replace(".json", f"_archived_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        shutil.copy(STATE_PATH, archive_path)
        print(f"✅ Old state archived → {archive_path}")

    # Archive old trade log
    if os.path.exists(TRADE_LOG):
        archive_log = TRADE_LOG.replace(".csv", f"_archived_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        shutil.copy(TRADE_LOG, archive_log)
        os.remove(TRADE_LOG)
        print(f"✅ Old trade log archived → {archive_log}")

    # Archive equity curve
    if os.path.exists(EQUITY_PATH):
        archive_eq = EQUITY_PATH.replace(".csv", f"_archived_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        shutil.copy(EQUITY_PATH, archive_eq)
        os.remove(EQUITY_PATH)
        print(f"✅ Old equity curve archived → {archive_eq}")

    # Write fresh broker state
    os.makedirs(TRADES_DIR, exist_ok=True)
    fresh_state = {
        "cash": STARTING_CAPITAL,
        "positions": {},
        "equity_history": [
            {
                "date": datetime.now().strftime("%Y-%m-%d"),
                "portfolio_value": STARTING_CAPITAL,
                "cash": STARTING_CAPITAL,
                "realised_pnl": 0.0,
                "unrealised_pnl": 0.0,
                "total_pnl": 0.0,
                "total_return": 0.0,
            }
        ],
        "realised_pnl": 0.0,
        "started_at": datetime.now().isoformat(),
        "initial_capital": STARTING_CAPITAL,
    }
    with open(STATE_PATH, "w") as f:
        json.dump(fresh_state, f, indent=2)

    print(f"\n🚀 Fresh paper account created!")
    print(f"   Starting capital : ${STARTING_CAPITAL:,.2f}")
    print(f"   Started at       : {fresh_state['started_at']}")
    print(f"\nNext steps:")
    print("   1. Run the pipeline:  python -m ciq_factor_system.cli --run-daily")
    print("   2. View dashboard:    python -m streamlit run Dashboard/app.py")
    print("   3. Schedule daily:    python -m ciq_factor_system.cli --schedule")
    print("=" * 50)

if __name__ == "__main__":
    confirm = input("\nThis will reset your paper trading account to $100,000.\nType YES to confirm: ")
    if confirm.strip().upper() == "YES":
        reset()
    else:
        print("Reset cancelled.")
