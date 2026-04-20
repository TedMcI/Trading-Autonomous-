"""
diagnose.py  —  Full system health check
Run: python diagnose.py
"""
import sys, os, json, time, importlib
from datetime import datetime

GREEN="\033[92m"; RED="\033[91m"; YELLOW="\033[93m"; BLUE="\033[94m"
BOLD="\033[1m";   RESET="\033[0m"

def ok(m):   print(f"  {GREEN}✅ PASS{RESET}  {m}")
def fail(m): print(f"  {RED}❌ FAIL{RESET}  {m}")
def warn(m): print(f"  {YELLOW}⚠️  WARN{RESET}  {m}")
def note(m): print(f"  {BLUE}ℹ️  INFO{RESET}  {m}")
def hdr(m):
    print(f"\n{BOLD}{'─'*60}")
    print(f"  {m}")
    print(f"{'─'*60}{RESET}")

R = {"pass":0,"fail":0,"warn":0}
def chk(cond, pm, fm, warning=False):
    if cond:   ok(pm);   R["pass"] += 1
    elif warning: warn(fm); R["warn"] += 1
    else:      fail(fm); R["fail"] += 1
    return cond

print(f"\n{BOLD}{'═'*60}")
print("  INSTITUTIONAL ALPHA ENGINE — DIAGNOSTIC")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'═'*60}{RESET}")

# ── 1. Packages ───────────────────────────────────────────────
hdr("1 / 8  PYTHON PACKAGES")
for pkg, desc in [
    ("streamlit","Dashboard"),("pandas","Data"),("numpy","Numerics"),
    ("yfinance","Market data"),("requests","HTTP"),("bs4","BeautifulSoup"),
    ("sklearn","ML (optional)"),
]:
    try:
        mod = importlib.import_module(pkg)
        ok(f"{pkg} {getattr(mod,'__version__','?')}  — {desc}")
        R["pass"] += 1
    except ImportError:
        if pkg == "sklearn": warn(f"{pkg} not installed (optional)"); R["warn"] += 1
        else: fail(f"{pkg} NOT installed"); R["fail"] += 1

# ── 2. Module files ───────────────────────────────────────────
hdr("2 / 8  ALL PIPELINE MODULES")
MODULES = {
    "./ciq_factor_system/pipeline/daily_pipeline.py":  "Main pipeline (16 steps)",
    "./ciq_factor_system/data_providers.py":           "Data provider abstraction",
    "./ciq_factor_system/features.py":                 "Feature engineering",
    "./ciq_factor_system/factors/multi_factor.py":     "Multi-factor scoring",
    "./ciq_factor_system/fundamentals_layer.py":       "Fund/Expectations/Sentiment layers",
    "./ciq_factor_system/fundamental_signals.py":      "Quick fundamental overlay",
    "./ciq_factor_system/technical_indicators.py":     "RSI, MACD, Bollinger",
    "./ciq_factor_system/news_sentiment.py":           "News sentiment",
    "./ciq_factor_system/earnings_calendar.py":        "Earnings calendar",
    "./ciq_factor_system/regime_filter.py":            "Regime detection",
    "./ciq_factor_system/optimizer/portfolio_optimizer.py": "Vol-targeting optimizer",
    "./ciq_factor_system/execution_model.py":          "Slippage / execution",
    "./ciq_factor_system/execution/paper_broker.py":   "Paper broker",
    "./ciq_factor_system/exit_logic.py":               "Score-decay exit system",
    "./ciq_factor_system/ai_analyst.py":               "AI multi-agent analyst",
    "./ciq_factor_system/factor_logger.py":            "Factor contribution logger",
    "./ciq_factor_system/scheduler.py":                "Daily scheduler",
    "./Dashboard/app.py":                              "Dashboard UI",
    "./reset_paper_trading.py":                        "Reset script",
    "./diagnose.py":                                   "This file",
}
for path, desc in MODULES.items():
    chk(os.path.exists(path), f"{path}  ({desc})", f"MISSING: {path}  ({desc})")

# ── 3. Imports ────────────────────────────────────────────────
hdr("3 / 8  PIPELINE MODULE IMPORTS")
IMPORT_TESTS = [
    ("ciq_factor_system.data_providers",           "get_provider",              "Provider factory"),
    ("ciq_factor_system.features",                 "build_features",            "Feature engineering"),
    ("ciq_factor_system.factors.multi_factor",     "build_multi_factor",        "Multi-factor scoring"),
    ("ciq_factor_system.fundamentals_layer",       "apply_enhanced_fundamentals","Fund/Exp/Sent layers"),
    ("ciq_factor_system.fundamental_signals",      "apply_fundamental_overlay", "Quick fund overlay"),
    ("ciq_factor_system.technical_indicators",     "add_technical_indicators",  "Technicals"),
    ("ciq_factor_system.earnings_calendar",        "fetch_earnings_calendar",   "Earnings calendar"),
    ("ciq_factor_system.regime_filter",            "detect_regime",             "Regime detection"),
    ("ciq_factor_system.optimizer.portfolio_optimizer","PortfolioOptimizer",    "Optimizer"),
    ("ciq_factor_system.execution_model",          "apply_execution_model",     "Execution model"),
    ("ciq_factor_system.execution.paper_broker",   "PaperBroker",               "Paper broker"),
    ("ciq_factor_system.exit_logic",               "ScoreDecayExitSystem",      "Exit logic"),
    ("ciq_factor_system.ai_analyst",               "run_ai_analyst",            "AI analyst"),
    ("ciq_factor_system.factor_logger",            "log_factor_contributions",  "Factor logger"),
    ("ciq_factor_system.scheduler",                "run_daily_scheduler",       "Scheduler"),
]
sys.path.insert(0, ".")
for mod_name, attr, desc in IMPORT_TESTS:
    try:
        mod = importlib.import_module(mod_name)
        chk(hasattr(mod, attr), f"{mod_name}.{attr}  — {desc}",
            f"{mod_name} missing {attr}")
    except Exception as e:
        fail(f"{mod_name}  — {desc}  ERROR: {e}"); R["fail"] += 1

# ── 4. State & outputs ────────────────────────────────────────
hdr("4 / 8  STATE & OUTPUT FILES")
state_path = "./outputs/trades/broker_state.json"
chk(os.path.exists("./outputs"),              "./outputs/ exists",   "./outputs/ missing")
chk(os.path.exists("./outputs/trades"),       "./outputs/trades/",   "./outputs/trades/ missing")
chk(os.path.exists("./data"),                 "./data/ exists",      "./data/ missing", warning=True)

if os.path.exists(state_path):
    try:
        with open(state_path) as f: state = json.load(f)
        cash  = state.get("cash",0); pos = len(state.get("positions",{}))
        hist  = len(state.get("equity_history",[]))
        ok(f"broker_state.json  cash=${cash:,.2f}  positions={pos}  history={hist}d")
        R["pass"] += 1
        initial = state.get("initial_capital",100_000)
        pv = state.get("equity_history",[{}])[-1].get("portfolio_value", cash)
        note(f"Portfolio: ${pv:,.2f}  |  P&L: ${pv-initial:+,.2f} ({(pv-initial)/initial*100:+.2f}%)")
    except Exception as e:
        fail(f"broker_state.json unreadable: {e}"); R["fail"] += 1
else:
    warn("broker_state.json not found — run reset_paper_trading.py"); R["warn"] += 1

for path, desc, req in [
    ("./outputs/equity_curve.csv",     "Equity curve",     False),
    ("./outputs/trades/trade_log.csv", "Trade log",        False),
    ("./outputs/daily_signals.csv",    "Daily signals",    False),
    ("./outputs/factor_contributions.csv", "Factor breakdown", False),
    ("./outputs/regime_log.csv",       "Regime log",       False),
]:
    chk(os.path.exists(path), f"{desc} exists ({path})",
        f"{desc} missing — run pipeline first", warning=not req)

if os.path.exists("./outputs/daily_signals.csv"):
    import pandas as pd
    df = pd.read_csv("./outputs/daily_signals.csv")
    ok(f"daily_signals.csv: {len(df)} tickers, {len(df.columns)} columns")
    R["pass"] += 1
    new_cols = ["fundamentals_score","expectations_score","sentiment_score",
                "rsi_14","news_sentiment","regime","days_to_earnings","ai_decision"]
    present = [c for c in new_cols if c in df.columns]
    if present:
        ok(f"New layer columns present: {present}")
        R["pass"] += 1
    else:
        warn("New layer columns not yet in signals — run pipeline to populate")
        R["warn"] += 1

# ── 5. Live data ──────────────────────────────────────────────
hdr("5 / 8  LIVE MARKET DATA (yfinance)")
try:
    import yfinance as yf
    print("  Fetching AAPL...")
    t0 = time.time()
    aapl_info = yf.Ticker("AAPL").info
    elapsed   = time.time() - t0
    price = aapl_info.get("currentPrice") or aapl_info.get("regularMarketPrice")
    chk(price and price > 0, f"AAPL = ${price:.2f}  ({elapsed:.1f}s)", "Live price failed")
    field_map = {"forwardPE":"FwdPE","pegRatio":"PEG","enterpriseToEbitda":"EV/EBITDA",
                 "beta":"Beta","targetMeanPrice":"Target","recommendationKey":"Rec",
                 "revenueGrowth":"RevGrowth","earningsGrowth":"EarnGrowth"}
    found = [v for k,v in field_map.items() if aapl_info.get(k) is not None]
    ok(f"Fields ({len(found)}/8): {', '.join(found)}"); R["pass"] += 1
except Exception as e:
    fail(f"yfinance failed: {e}"); R["fail"] += 1

# ── 6. Data provider ──────────────────────────────────────────
hdr("6 / 8  DATA PROVIDER ABSTRACTION")
try:
    from ciq_factor_system.data_providers import get_provider
    prov = get_provider("yfinance")
    ok("YFinanceProvider instantiated"); R["pass"] += 1
    for method in ["get_prices","get_fundamentals","get_estimates","get_sentiment"]:
        chk(hasattr(prov, method), f"provider.{method}() exists", f"Missing {method}")
    # Quick test
    import pandas as pd
    fund = prov.get_fundamentals(["AAPL"])
    chk(not fund.empty, f"get_fundamentals: {len(fund.columns)} columns returned",
        "get_fundamentals returned empty")
except Exception as e:
    fail(f"Data provider test failed: {e}"); R["fail"] += 1

# ── 7. Paper broker ───────────────────────────────────────────
hdr("7 / 8  PAPER BROKER (with slippage)")
try:
    from ciq_factor_system.execution.paper_broker import PaperBroker
    broker  = PaperBroker(initial_capital=100_000, output_dir="./outputs")
    val     = broker.get_portfolio_value()
    summary = broker.get_summary()
    chk(val > 0,
        f"Loaded  value=${val:,.2f}  cash=${summary['cash']:,.2f}  pos={summary['num_positions']}",
        "Paper broker failed to load")
    chk(hasattr(broker, "_fill_price"), "Slippage model present (_fill_price)",
        "Slippage model missing")
    note(f"P&L: ${summary['total_pnl']:+,.2f} ({summary['total_return']*100:+.2f}%)"
         f"  |  Total slippage paid: ${summary.get('total_slippage',0):,.2f}")
    R["pass"] += 1
except Exception as e:
    fail(f"Paper broker error: {e}"); R["fail"] += 1

# ── 8. Regime + exit ──────────────────────────────────────────
hdr("8 / 8  REGIME FILTER + EXIT LOGIC")
try:
    from ciq_factor_system.regime_filter import detect_regime
    ok("detect_regime imported"); R["pass"] += 1
except Exception as e:
    fail(f"Regime filter: {e}"); R["fail"] += 1

try:
    from ciq_factor_system.exit_logic import ScoreDecayExitSystem, PositionState
    es = ScoreDecayExitSystem()
    ok("ScoreDecayExitSystem instantiated"); R["pass"] += 1
    ps = PositionState("AAPL","long",0.8,0.1,150.0,"2026-01-01")
    import pandas as pd
    dec = es.evaluate(ps, pd.Series({"composite_score":0.6,"close":155.0,"ret_20d":0.02}), 500)
    ok(f"Exit evaluation: exit={dec.exit}  reason={dec.reason}"); R["pass"] += 1
except Exception as e:
    fail(f"Exit logic: {e}"); R["fail"] += 1

try:
    from ciq_factor_system.earnings_calendar import fetch_earnings_calendar
    ok("Earnings calendar importable"); R["pass"] += 1
except Exception as e:
    fail(f"Earnings calendar: {e}"); R["fail"] += 1

# ── Summary ───────────────────────────────────────────────────
print(f"\n{BOLD}{'═'*60}")
print("  DIAGNOSTIC SUMMARY")
print(f"{'═'*60}{RESET}")
print(f"  {GREEN}✅ Passed  : {R['pass']}{RESET}")
print(f"  {YELLOW}⚠️  Warnings: {R['warn']}{RESET}")
print(f"  {RED}❌ Failed  : {R['fail']}{RESET}")
print(f"{'─'*60}")

if R["fail"] == 0:
    print(f"  {GREEN}{BOLD}🚀 ALL SYSTEMS GO — 16-step institutional pipeline ready!{RESET}")
    print()
    print("  Commands:")
    print("    python reset_paper_trading.py               ← fresh $100k")
    print("    python -m ciq_factor_system.cli --run-daily ← run pipeline")
    print("    python -m ciq_factor_system.cli --schedule  ← auto-daily 9:35am")
    print("    python -m streamlit run Dashboard/app.py    ← dashboard")
else:
    print(f"  {RED}{BOLD}❌ Fix failures above before running{RESET}")
    print()
    print("  pip install yfinance streamlit beautifulsoup4 requests pandas numpy")

print(f"{'═'*60}\n")
