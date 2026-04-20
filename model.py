from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from .config import SystemConfig
from .regime import regime_base_weights


@dataclass(slots=True)
class ModelOutput:
    scored_panel: pd.DataFrame
    weights: Dict[str, float]
    weight_history: pd.DataFrame
    diagnostics: pd.DataFrame


def equal_weight_model(panel: pd.DataFrame, feature_columns: list[str]) -> ModelOutput:
    if not feature_columns:
        raise ValueError("No feature columns available for ranking.")
    weights = {column: 1.0 / len(feature_columns) for column in feature_columns}
    scored = panel.copy()
    scored["composite_score"] = sum(scored[column] * weight for column, weight in weights.items())
    scored["rank_desc"] = scored.groupby("rebalance_date")["composite_score"].rank(ascending=False, method="first")
    scored["rank_asc"] = scored.groupby("rebalance_date")["composite_score"].rank(ascending=True, method="first")
    weight_history = pd.DataFrame(
        [{"rebalance_date": date, "factor": factor, "weight": weight} for date in scored["rebalance_date"].drop_duplicates() for factor, weight in weights.items()]
    )
    diagnostics = pd.DataFrame()
    return ModelOutput(scored_panel=scored, weights=weights, weight_history=weight_history, diagnostics=diagnostics)


def simple_validated_tilt(panel: pd.DataFrame, feature_columns: list[str], logger) -> Dict[str, float]:
    if len(feature_columns) <= 1:
        return {column: 1.0 for column in feature_columns}
    logger.info("Optional optimized model requested: using conservative inverse-vol tilt with normalized weights")
    variances = panel[feature_columns].var().replace(0, pd.NA)
    inv = (1 / variances).fillna(0)
    if inv.sum() == 0:
        return {column: 1.0 / len(feature_columns) for column in feature_columns}
    normalized = inv / inv.sum()
    return normalized.to_dict()


def compute_forward_returns(panel: pd.DataFrame) -> pd.DataFrame:
    working = panel[["company_id", "rebalance_date", "price"]].copy()
    working["forward_return"] = working.groupby("company_id")["price"].shift(-1) / working["price"] - 1
    return working[["company_id", "rebalance_date", "forward_return"]]


def trailing_factor_multipliers(panel: pd.DataFrame, feature_columns: list[str], config: SystemConfig) -> pd.DataFrame:
    joined = panel.merge(compute_forward_returns(panel), on=["company_id", "rebalance_date"], how="left")
    rows = []
    for factor in feature_columns:
        by_date = joined.groupby("rebalance_date").apply(
            lambda frame: frame[[factor, "forward_return"]].corr().iloc[0, 1]
            if frame[[factor, "forward_return"]].dropna().shape[0] >= 5
            else np.nan
        )
        # Use one-period lag so we never look ahead into the current rebalance
        ic_lagged = by_date.shift(1)
        # EWMA decay: responds faster to recent regime shifts than a fixed window.
        # Half-life = rolling_weight_window / 2 periods.
        halflife = max(config.rolling_weight_window // 2, 1)
        ewma_ic = ic_lagged.ewm(halflife=halflife, min_periods=3).mean()
        # Also compute rolling IC over the full window for comparison / fallback
        rolling_ic = ic_lagged.rolling(config.rolling_weight_window, min_periods=3).mean()
        # Blend: 70% EWMA (responsive) + 30% rolling (stable)
        blended_ic = 0.7 * ewma_ic.fillna(0.0) + 0.3 * rolling_ic.fillna(0.0)
        for rebalance_date, value in blended_ic.items():
            rows.append({"rebalance_date": rebalance_date, "factor": factor, "multiplier_raw": value})
    multipliers = pd.DataFrame(rows)
    if multipliers.empty:
        return multipliers
    multipliers["multiplier_raw"] = multipliers["multiplier_raw"].fillna(0.0)
    multipliers["multiplier"] = (
        1.0 + multipliers["multiplier_raw"].clip(lower=-0.25, upper=0.25)
    ).clip(lower=config.min_weight_multiplier, upper=config.max_weight_multiplier)
    return multipliers[["rebalance_date", "factor", "multiplier"]]


def adaptive_regime_model(
    panel: pd.DataFrame,
    feature_columns: list[str],
    regime_map: pd.DataFrame,
    config: SystemConfig,
    logger,
) -> ModelOutput:
    if not feature_columns:
        raise ValueError("No feature columns available for ranking.")
    scored = panel.merge(regime_map, on="rebalance_date", how="left").copy()
    base = regime_base_weights()
    multipliers = trailing_factor_multipliers(scored, feature_columns, config)
    weight_rows = []
    diagnostics_rows = []
    scored["composite_score"] = 0.0
    for rebalance_date, idx in scored.groupby("rebalance_date").groups.items():
        regime = scored.loc[idx, "regime"].dropna().iloc[0] if scored.loc[idx, "regime"].notna().any() else "bull_volatile"
        raw_regime = scored.loc[idx, "raw_regime"].dropna().iloc[0] if "raw_regime" in scored.columns and scored.loc[idx, "raw_regime"].notna().any() else regime
        base_weights = {factor: base.get(regime, {}).get(factor, 1.0 / len(feature_columns)) for factor in feature_columns}
        total_base = sum(base_weights.values())
        if total_base == 0:
            base_weights = {factor: 1.0 / len(feature_columns) for factor in feature_columns}
        else:
            base_weights = {factor: weight / total_base for factor, weight in base_weights.items()}

        rebalance_multipliers = multipliers[multipliers["rebalance_date"] == rebalance_date].set_index("factor")["multiplier"].to_dict()
        weighted = {factor: base_weights[factor] * rebalance_multipliers.get(factor, 1.0) for factor in feature_columns}
        total_weight = sum(weighted.values())
        if total_weight == 0:
            weighted = {factor: 1.0 / len(feature_columns) for factor in feature_columns}
        else:
            weighted = {factor: value / total_weight for factor, value in weighted.items()}
        score = sum(scored.loc[idx, factor].fillna(0.0) * weighted[factor] for factor in feature_columns)
        if "freshness_score" in scored.columns:
            score = score + scored.loc[idx, "freshness_score"].fillna(0.0)
        scored.loc[idx, "composite_score"] = score
        for factor, weight in weighted.items():
            weight_rows.append({"rebalance_date": rebalance_date, "factor": factor, "weight": weight, "regime": regime})
        diagnostics_rows.append(
            {
                "rebalance_date": rebalance_date,
                "regime": regime,
                "raw_regime": raw_regime,
                "regime_changed": bool(scored.loc[idx, "regime_changed"].dropna().iloc[0]) if "regime_changed" in scored.columns and scored.loc[idx, "regime_changed"].notna().any() else False,
                "avg_composite_score": float(score.mean()) if hasattr(score, "mean") else float(np.nan),
            }
        )

    scored["rank_desc"] = scored.groupby("rebalance_date")["composite_score"].rank(ascending=False, method="first")
    scored["rank_asc"] = scored.groupby("rebalance_date")["composite_score"].rank(ascending=True, method="first")
    avg_weights = pd.DataFrame(weight_rows).groupby("factor")["weight"].mean().to_dict()
    logger.info("Adaptive regime model applied using walk-forward trailing factor multipliers")
    return ModelOutput(
        scored_panel=scored,
        weights=avg_weights,
        weight_history=pd.DataFrame(weight_rows),
        diagnostics=pd.DataFrame(diagnostics_rows),
    )
