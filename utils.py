from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def coerce_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.tz_localize(None)


def coerce_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def find_file(input_dir: Path, stem_fragment: str) -> Optional[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        return None
    candidates = sorted(
        [
            path
            for path in input_dir.iterdir()
            if path.is_file() and stem_fragment.lower() in path.stem.lower()
        ]
    )
    return candidates[0] if candidates else None


def load_tabular_file(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file format: {path}")


def winsorize_series(series: pd.Series, clip: float) -> pd.Series:
    if series.dropna().empty:
        return series
    lower = series.quantile(clip)
    upper = series.quantile(1 - clip)
    return series.clip(lower=lower, upper=upper)


def robust_zscore(series: pd.Series) -> pd.Series:
    valid = series.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index)
    std = valid.std(ddof=0)
    if std == 0 or np.isnan(std):
        return pd.Series(0.0, index=series.index)
    return (series - valid.mean()) / std


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    denominator = denominator.replace({0: np.nan})
    return numerator / denominator


def annualized_sharpe(returns: pd.Series, periods_per_year: int = 12) -> float:
    returns = returns.dropna()
    if returns.empty or returns.std(ddof=0) == 0:
        return 0.0
    return float(np.sqrt(periods_per_year) * returns.mean() / returns.std(ddof=0))


def max_drawdown(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return 0.0
    running_max = equity_curve.cummax()
    drawdowns = equity_curve / running_max - 1.0
    return float(drawdowns.min())
