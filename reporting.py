from __future__ import annotations

from pathlib import Path

import pandas as pd


def explain_signal_row(row: pd.Series) -> str:
    drivers = [
        ("value", row.get("value_score")),
        ("quality", row.get("quality_score")),
        ("momentum", row.get("momentum_score")),
        ("revisions", row.get("revisions_score")),
        ("differentiated", row.get("differentiated_score")),
    ]
    ranked = sorted([(name, value) for name, value in drivers if pd.notna(value)], key=lambda item: item[1], reverse=True)
    if not ranked:
        return "Insufficient factor coverage."
    top = ", ".join([f"{name}={value:.2f}" for name, value in ranked[:2]])
    freshness = row.get("freshness_score")
    earnings = row.get("days_to_earnings")
    freshness_text = f"; freshness={freshness:.2f}" if pd.notna(freshness) else ""
    earnings_text = f"; earnings_in_days={int(earnings)}" if pd.notna(earnings) else ""
    return f"Primary drivers: {top}{freshness_text}{earnings_text}"


def build_signal_output(scored_panel: pd.DataFrame, long_count: int = 20, short_count: int = 20) -> pd.DataFrame:
    latest_date = scored_panel["rebalance_date"].max()
    latest = scored_panel[scored_panel["rebalance_date"] == latest_date].copy()
    latest["signal_bucket"] = "neutral"
    latest = latest.sort_values("composite_score", ascending=False)
    if long_count > 0:
        latest.iloc[: min(long_count, len(latest)), latest.columns.get_loc("signal_bucket")] = "long_candidate"
    if short_count > 0:
        short_idx = latest.tail(min(short_count, len(latest))).index
        latest.loc[short_idx, "signal_bucket"] = "avoid_or_short"
    latest["signal_explanation"] = latest.apply(explain_signal_row, axis=1)
    return latest


def build_signal_history(scored_panel: pd.DataFrame) -> pd.DataFrame:
    history = scored_panel.copy()
    history["signal_explanation"] = history.apply(explain_signal_row, axis=1)
    return history.sort_values(["rebalance_date", "composite_score"], ascending=[True, False])


def write_outputs(
    output_dir: Path,
    signals: pd.DataFrame,
    signal_history: pd.DataFrame,
    diagnostics: pd.DataFrame,
    factor_coverage: pd.DataFrame,
    model_diagnostics: pd.DataFrame,
    portfolio: pd.DataFrame,
    backtest_summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    returns: pd.DataFrame,
    decay_summary: pd.DataFrame,
    weight_history: pd.DataFrame,
    forward_monitor: pd.DataFrame,
    exposure_monitor: pd.DataFrame,
    accuracy_monitor: pd.DataFrame,
    kill_switch_report: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    signals.to_csv(output_dir / "ranked_signals.csv", index=False)
    signal_history.to_csv(output_dir / "signal_history.csv", index=False)
    diagnostics.to_csv(output_dir / "factor_diagnostics.csv", index=False)
    factor_coverage.to_csv(output_dir / "factor_coverage.csv", index=False)
    model_diagnostics.to_csv(output_dir / "model_diagnostics.csv", index=False)
    portfolio.to_csv(output_dir / "portfolio_targets.csv", index=False)
    backtest_summary.to_csv(output_dir / "backtest_summary.csv", index=False)
    regime_summary.to_csv(output_dir / "regime_summary.csv", index=False)
    returns.to_csv(output_dir / "returns_history.csv", index=False)
    decay_summary.to_csv(output_dir / "factor_decay.csv", index=False)
    weight_history.to_csv(output_dir / "adaptive_weight_history.csv", index=False)
    forward_monitor.to_csv(output_dir / "forward_monitor.csv", index=False)
    exposure_monitor.to_csv(output_dir / "exposure_monitor.csv", index=False)
    accuracy_monitor.to_csv(output_dir / "accuracy_monitor.csv", index=False)
    kill_switch_report.to_csv(output_dir / "kill_switch_report.csv", index=False)
