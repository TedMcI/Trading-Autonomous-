"""
exit_logic.py  ─  SCORE-DECAY EXIT SYSTEM
══════════════════════════════════════════
Replaces static exit rules with a dynamic, multi-signal exit engine.

Exit triggers (ANY one fires the exit):

  1. Score decay:        composite_score dropped X% vs entry percentile
  2. Rank deterioration: rank fell more than N percentile points
  3. Momentum reversal:  negative price slope confirmed over M days
  4. Drawdown guard:     position drawdown exceeds max (as backstop)
  5. Time exit:          max holding periods exceeded

Score-decay is the PRIMARY driver. Drawdown is a backstop, not the main rule.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PositionState:
    """Track per-position state for exit logic."""
    ticker: str
    side: str                    # "long" | "short"
    entry_score: float           # composite_score at entry
    entry_rank_pct: float        # rank percentile at entry (0=best, 1=worst)
    entry_price: float
    entry_date: object           # date
    peak_return: float = 0.0
    drawdown: float = 0.0
    holding_periods: int = 0
    score_history: List[float] = field(default_factory=list)
    rank_history: List[float]  = field(default_factory=list)


@dataclass
class ExitDecision:
    exit: bool
    reason: str
    urgency: float = 0.0  # 0=hold, 1=exit immediately, 0.5=reduce


class ScoreDecayExitSystem:
    """
    Dynamic exit system based on score decay, rank drift and momentum.
    """

    def __init__(
        self,
        # Score decay
        score_decay_threshold: float = 0.40,   # exit if score dropped 40% from entry
        # Rank deterioration
        rank_drift_threshold: float = 0.25,    # exit if rank worsened 25 percentile points
        rank_drift_periods: int = 3,           # measure over this many periods
        # Momentum reversal
        momentum_reversal_threshold: float = -0.05,  # exit if 1-period return < -5%
        momentum_confirmation_periods: int = 2,      # must be negative for N periods
        # Drawdown backstop
        max_position_drawdown: float = 0.15,
        # Time limit
        max_holding_periods: int = 12,
    ):
        self.score_decay_threshold = score_decay_threshold
        self.rank_drift_threshold = rank_drift_threshold
        self.rank_drift_periods = rank_drift_periods
        self.momentum_reversal_threshold = momentum_reversal_threshold
        self.momentum_confirmation_periods = momentum_confirmation_periods
        self.max_position_drawdown = max_position_drawdown
        self.max_holding_periods = max_holding_periods

    def evaluate(
        self,
        state: PositionState,
        current_row: pd.Series,
        current_universe_size: int,
    ) -> ExitDecision:
        """
        Evaluate whether to exit a position.

        Parameters
        ----------
        state                 : PositionState for this ticker
        current_row           : Latest scored row for this ticker
        current_universe_size : Total number of eligible stocks
        """
        ticker = state.ticker
        side   = state.side

        # ── Current metrics ───────────────────────────────────
        current_score    = float(current_row.get("composite_score", state.entry_score))
        current_rank_pct = float(current_row.get("long_rank_pct" if side == "long" else "short_rank_pct", 0.5))
        current_price    = float(current_row.get("close", state.entry_price))
        mom_1p           = float(current_row.get("ret_20d", 0.0) or 0.0)

        # Update history
        state.score_history.append(current_score)
        state.rank_history.append(current_rank_pct)
        state.holding_periods += 1

        # Update drawdown
        if side == "long":
            period_return = current_price / state.entry_price - 1
        else:
            period_return = state.entry_price / current_price - 1
        state.peak_return = max(state.peak_return, period_return)
        state.drawdown = period_return - state.peak_return

        # ── EXIT RULE 1: Score decay ──────────────────────────
        # Score dropped significantly relative to entry score
        if abs(state.entry_score) > 0.1:
            score_decay = (state.entry_score - current_score) / abs(state.entry_score)
            if side == "short":
                score_decay = -score_decay  # for shorts: score rising = bad
            if score_decay > self.score_decay_threshold:
                return ExitDecision(True, "score_decay", urgency=0.8)

        # ── EXIT RULE 2: Rank deterioration ───────────────────
        if len(state.rank_history) >= self.rank_drift_periods:
            old_rank = state.rank_history[-self.rank_drift_periods]
            rank_drift = current_rank_pct - old_rank   # positive = worsened (higher percentile)
            if side == "long" and rank_drift > self.rank_drift_threshold:
                return ExitDecision(True, "rank_deterioration", urgency=0.7)
            if side == "short" and rank_drift < -self.rank_drift_threshold:
                return ExitDecision(True, "rank_deterioration", urgency=0.7)

        # ── EXIT RULE 3: Momentum reversal (confirmed) ────────
        if len(state.score_history) >= self.momentum_confirmation_periods:
            recent_scores = state.score_history[-self.momentum_confirmation_periods:]
            score_slope = recent_scores[-1] - recent_scores[0]
            if side == "long":
                mom_reversal = mom_1p < self.momentum_reversal_threshold
                score_falling = score_slope < -0.20
                if mom_reversal and score_falling:
                    return ExitDecision(True, "momentum_reversal", urgency=0.9)
            else:
                mom_reversal = mom_1p > abs(self.momentum_reversal_threshold)
                score_rising = score_slope > 0.20
                if mom_reversal and score_rising:
                    return ExitDecision(True, "momentum_reversal", urgency=0.9)

        # ── EXIT RULE 4: Drawdown backstop ────────────────────
        if state.drawdown <= -self.max_position_drawdown:
            return ExitDecision(True, "max_drawdown", urgency=1.0)

        # ── EXIT RULE 5: Max holding period ───────────────────
        if state.holding_periods >= self.max_holding_periods:
            return ExitDecision(True, "time_exit", urgency=0.5)

        return ExitDecision(False, "hold", urgency=0.0)


# ── Global exit system instance (default settings) ────────────
_DEFAULT_EXIT = ScoreDecayExitSystem()


def should_exit(
    state: PositionState,
    current_row: pd.Series,
    universe_size: int,
    exit_system: Optional[ScoreDecayExitSystem] = None,
) -> Tuple[bool, str]:
    """Convenience wrapper — returns (exit_bool, reason_str)."""
    es = exit_system or _DEFAULT_EXIT
    decision = es.evaluate(state, current_row, universe_size)
    return decision.exit, decision.reason
