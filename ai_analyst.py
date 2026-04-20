"""
ai_analyst.py
────────────────────────────────────────────────────────────
Multi-agent AI analyst layer powered by Claude.
Mirrors TradingAgents' approach but applied to YOUR
top-ranked stocks after the factor model runs.

Agents:
  1. Fundamental Analyst  — evaluates valuation & financials
  2. Technical Analyst    — reads RSI, MACD, Bollinger signals
  3. Sentiment Analyst    — reads news sentiment
  4. Bull Researcher      — makes the case FOR the trade
  5. Bear Researcher      — makes the case AGAINST the trade
  6. Risk Manager         — evaluates downside risk
  7. Portfolio Manager    — final BUY / HOLD / SKIP decision

Requires: ANTHROPIC_API_KEY environment variable
Falls back gracefully if not set.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime

import pandas as pd

logger = logging.getLogger(__name__)

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
MODEL = "claude-sonnet-4-20250514"


def _call_claude(system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    """Call Claude API. Returns empty string on failure."""
    if not ANTHROPIC_API_KEY:
        return ""
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        msg = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        return msg.content[0].text.strip()
    except Exception as e:
        logger.debug("Claude API call failed: %s", e)
        return ""


def _build_stock_context(row: pd.Series, headlines: list[str] | None = None) -> str:
    """Build a compact data summary for one stock."""
    ctx = f"""
TICKER: {row.get('ticker', 'N/A')}
SECTOR: {row.get('sector', 'N/A')}

FACTOR SCORES (z-scores, higher = better):
  Composite Score : {row.get('score', 'N/A')}
  Value Score     : {row.get('value_score', 'N/A')}
  Quality Score   : {row.get('quality_score', 'N/A')}
  Momentum Score  : {row.get('momentum_score', 'N/A')}
  Revisions Score : {row.get('revisions_score', 'N/A')}

FUNDAMENTALS:
  Forward P/E     : {row.get('forward_pe', 'N/A')}
  PEG Ratio       : {row.get('peg_ratio', 'N/A')}
  EV/EBITDA       : {row.get('ev_ebitda', 'N/A')}
  Revenue Growth  : {row.get('revenue_growth', 'N/A')}%
  EPS Growth      : {row.get('eps_growth', 'N/A')}%
  Debt/EBITDA     : {row.get('debt_ebitda', 'N/A')}
  Analyst Target  : ${row.get('analyst_target', 'N/A')}
  Upside to Target: {row.get('upside_pct', 'N/A')}%
  Recommendation  : {row.get('recommendation', 'N/A')}

TECHNICALS:
  RSI (14)        : {row.get('rsi_14', 'N/A')}
  MACD Histogram  : {row.get('macd_hist', 'N/A')}
  Bollinger %B    : {row.get('bb_pctb', 'N/A')}
  Stochastic K    : {row.get('stoch_k', 'N/A')}
  Technical Score : {row.get('technical_score', 'N/A')}

PRICE & MOMENTUM:
  Current Price   : ${row.get('close', 'N/A')}
  5-day Return    : {row.get('ret_5d', 'N/A')}
  20-day Return   : {row.get('ret_20d', 'N/A')}
  12-1 Momentum   : {row.get('mom_12_1', 'N/A')}
  Volatility (20d): {row.get('vol_20d', 'N/A')}

NEWS SENTIMENT:
  Score           : {row.get('news_sentiment', 'N/A')} (-1 bearish to +1 bullish)
  Recent Headlines: {chr(10).join(f'  - {h}' for h in (headlines or [])) or '  None available'}
"""
    return ctx.strip()


def _fundamental_analyst(ctx: str) -> str:
    system = (
        "You are a Fundamental Analyst at a quantitative hedge fund. "
        "Your job is to evaluate a stock's valuation and financial health. "
        "Be concise — 3-4 sentences max. Focus on: is it cheap or expensive? "
        "Is the growth real? Any red flags in the balance sheet?"
    )
    return _call_claude(system, f"Analyze this stock's fundamentals:\n\n{ctx}")


def _technical_analyst(ctx: str) -> str:
    system = (
        "You are a Technical Analyst. Analyze the provided RSI, MACD, Bollinger Bands, "
        "and momentum signals. Be concise — 3-4 sentences. "
        "Is the stock technically strong or weak? Is momentum accelerating or fading? "
        "Any overbought/oversold signals?"
    )
    return _call_claude(system, f"Analyze the technical setup:\n\n{ctx}")


def _sentiment_analyst(ctx: str) -> str:
    system = (
        "You are a Sentiment Analyst. Evaluate the news sentiment and analyst consensus. "
        "Be concise — 2-3 sentences. Is the news flow positive or negative? "
        "Does analyst sentiment support the trade?"
    )
    return _call_claude(system, f"Analyze the sentiment:\n\n{ctx}")


def _bull_researcher(ctx: str, fund: str, tech: str, sent: str) -> str:
    system = (
        "You are the Bull Researcher. Make the strongest case FOR buying this stock. "
        "Use the analyst reports provided. Be persuasive but evidence-based. 3-4 sentences."
    )
    prompt = f"""Stock data:
{ctx}

Fundamental Analysis: {fund}
Technical Analysis: {tech}
Sentiment Analysis: {sent}

Make the bull case for buying this stock."""
    return _call_claude(system, prompt)


def _bear_researcher(ctx: str, fund: str, tech: str, sent: str) -> str:
    system = (
        "You are the Bear Researcher. Make the strongest case AGAINST buying this stock. "
        "What are the risks? What could go wrong? Be critical and evidence-based. 3-4 sentences."
    )
    prompt = f"""Stock data:
{ctx}

Fundamental Analysis: {fund}
Technical Analysis: {tech}
Sentiment Analysis: {sent}

Make the bear case against buying this stock."""
    return _call_claude(system, prompt)


def _risk_manager(ctx: str, bull: str, bear: str, target_weight: float) -> str:
    system = (
        "You are the Risk Manager at a hedge fund. "
        "Evaluate position sizing and downside risk. "
        "Is the proposed weight appropriate given the risks? "
        "Any concerns about volatility, leverage, or liquidity? 3-4 sentences."
    )
    prompt = f"""Stock data:
{ctx}
Proposed portfolio weight: {target_weight:.1%}

Bull case: {bull}
Bear case: {bear}

Provide your risk assessment."""
    return _call_claude(system, prompt)


def _portfolio_manager(
    ticker: str, ctx: str, fund: str, tech: str, sent: str,
    bull: str, bear: str, risk: str, target_weight: float
) -> dict:
    system = (
        "You are the Portfolio Manager making the final trading decision. "
        "Review all analyst reports and give a final verdict. "
        "Respond ONLY with a valid JSON object, no other text. "
        'Format: {"decision": "BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SKIP", '
        '"confidence": 0.0-1.0, "weight_adjustment": -1.0-1.0, "reasoning": "one sentence"}'
    )
    prompt = f"""Ticker: {ticker}
Proposed weight: {target_weight:.1%}

Fundamental Analyst: {fund}
Technical Analyst: {tech}
Sentiment Analyst: {sent}
Bull Researcher: {bull}
Bear Researcher: {bear}
Risk Manager: {risk}

Make the final portfolio decision as JSON."""

    raw = _call_claude(system, prompt, max_tokens=200)
    try:
        # Clean up any markdown
        raw = raw.strip().strip("```json").strip("```").strip()
        result = json.loads(raw)
        result["ticker"] = ticker
        return result
    except Exception:
        return {
            "ticker": ticker,
            "decision": "HOLD",
            "confidence": 0.5,
            "weight_adjustment": 0.0,
            "reasoning": "Could not parse AI decision — defaulting to HOLD",
        }


# ══════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════
def run_ai_analyst(
    scored_df: pd.DataFrame,
    news_df: pd.DataFrame | None = None,
    output_dir: str = "./outputs",
    top_n: int = 15,
    ai_weight: float = 0.15,
) -> pd.DataFrame:
    """
    Run the full multi-agent AI analyst pipeline on the top N stocks.

    Steps:
      1. Fundamental Analyst   → per ticker
      2. Technical Analyst     → per ticker
      3. Sentiment Analyst     → per ticker
      4. Bull Researcher       → per ticker
      5. Bear Researcher       → per ticker
      6. Risk Manager          → per ticker
      7. Portfolio Manager     → final BUY/HOLD/SKIP + weight adjustment

    If ANTHROPIC_API_KEY is not set, skips gracefully.
    """
    if not ANTHROPIC_API_KEY:
        logger.warning(
            "ANTHROPIC_API_KEY not set — AI analyst skipped. "
            "Set it with: set ANTHROPIC_API_KEY=sk-ant-..."
        )
        return scored_df

    if scored_df.empty:
        return scored_df

    # Only run on top N candidates to manage API cost & time
    candidates = scored_df.sort_values("score", ascending=False).head(top_n).copy()
    logger.info("🤖 Running AI analyst on top %d stocks...", len(candidates))

    # Build news lookup
    headlines_map: dict[str, list[str]] = {}
    if news_df is not None and not news_df.empty and "headlines" in news_df.columns:
        for _, row in news_df.iterrows():
            t = row.get("ticker", "")
            h = row.get("headlines", [])
            if isinstance(h, list):
                headlines_map[t] = h

    all_reports = []
    decisions   = []

    for i, (_, row) in enumerate(candidates.iterrows()):
        ticker = row.get("ticker", f"TICKER_{i}")
        weight = float(row.get("target_weight", 0.02))

        logger.info("  Analyzing %s (%d/%d)...", ticker, i + 1, len(candidates))

        ctx = _build_stock_context(row, headlines_map.get(ticker))

        # Run agents sequentially (each builds on previous)
        fund = _fundamental_analyst(ctx)
        tech = _technical_analyst(ctx)
        sent = _sentiment_analyst(ctx)
        bull = _bull_researcher(ctx, fund, tech, sent)
        bear = _bear_researcher(ctx, fund, tech, sent)
        risk = _risk_manager(ctx, bull, bear, weight)
        pm   = _portfolio_manager(ticker, ctx, fund, tech, sent, bull, bear, risk, weight)

        report = {
            "ticker":              ticker,
            "timestamp":           datetime.now().isoformat(),
            "factor_score":        round(float(row.get("score", 0)), 4),
            "proposed_weight":     round(weight, 4),
            "fundamental_analysis": fund,
            "technical_analysis":   tech,
            "sentiment_analysis":   sent,
            "bull_case":            bull,
            "bear_case":            bear,
            "risk_assessment":      risk,
            "ai_decision":          pm.get("decision", "HOLD"),
            "ai_confidence":        pm.get("confidence", 0.5),
            "weight_adjustment":    pm.get("weight_adjustment", 0.0),
            "ai_reasoning":         pm.get("reasoning", ""),
        }
        all_reports.append(report)
        decisions.append(pm)

        # Brief pause to respect rate limits
        time.sleep(0.5)

    # Save full reports
    os.makedirs(output_dir, exist_ok=True)
    reports_df = pd.DataFrame(all_reports)
    reports_df.to_csv(f"{output_dir}/ai_analyst_reports.csv", index=False)
    logger.info("AI reports saved → %s/ai_analyst_reports.csv", output_dir)

    # ── Apply AI decisions to portfolio weights ────────────
    DECISION_MULTIPLIERS = {
        "BUY":         1.30,
        "OVERWEIGHT":  1.15,
        "HOLD":        1.00,
        "UNDERWEIGHT": 0.60,
        "SKIP":        0.00,
    }

    out = scored_df.copy()

    for dec in decisions:
        ticker   = dec.get("ticker")
        decision = dec.get("decision", "HOLD").upper()
        confidence = float(dec.get("confidence", 0.5))
        multiplier = DECISION_MULTIPLIERS.get(decision, 1.0)

        # Blend: high confidence → multiplier has full effect
        blended = 1.0 + (multiplier - 1.0) * confidence

        mask = out["ticker"] == ticker
        if mask.any():
            out.loc[mask, "target_weight"] *= blended
            out.loc[mask, "ai_decision"]   = decision
            out.loc[mask, "ai_confidence"] = round(confidence, 2)
            out.loc[mask, "ai_reasoning"]  = dec.get("reasoning", "")

    # Re-normalise weights after AI adjustments
    total = out["target_weight"].sum()
    if total > 0:
        out["target_weight"] /= total

    bought  = sum(1 for d in decisions if d.get("decision") in ["BUY", "OVERWEIGHT"])
    skipped = sum(1 for d in decisions if d.get("decision") == "SKIP")
    logger.info(
        "AI analyst complete: %d BUY/OVERWEIGHT, %d HOLD, %d SKIP",
        bought, len(decisions) - bought - skipped, skipped
    )

    return out
