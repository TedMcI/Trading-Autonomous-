from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import SystemConfig
from .schema import CANONICAL_SCHEMAS, example_csv_format
from .utils import coerce_datetime, coerce_numeric, find_file, load_tabular_file


@dataclass(slots=True)
class DatasetSpec:
    name: str
    required_columns: List[str]
    date_columns: List[str]
    numeric_columns: List[str]


@dataclass(slots=True)
class MissingFileInfo:
    dataset_name: str
    expected_fragment: str
    example_columns: List[str]


DATASET_SPECS: Dict[str, DatasetSpec] = {
    "fundamentals": DatasetSpec(
        "fundamentals",
        CANONICAL_SCHEMAS["fundamentals"]["required"],
        ["report_date"],
        ["revenue", "ebitda", "net_income", "debt", "cash", "roe"],
    ),
    "estimates": DatasetSpec(
        "estimates",
        CANONICAL_SCHEMAS["estimates"]["required"],
        ["snapshot_date"],
        ["eps_ntm", "eps_revision_30d", "eps_revision_90d"],
    ),
    "prices": DatasetSpec(
        "prices",
        CANONICAL_SCHEMAS["prices"]["required"],
        ["date"],
        ["close", "volume"],
    ),
    "membership": DatasetSpec(
        "membership",
        CANONICAL_SCHEMAS["membership"]["required"],
        ["member_from", "member_to"],
        [],
    ),
    "classification": DatasetSpec(
        "classification",
        CANONICAL_SCHEMAS["classification"]["required"],
        [],
        [],
    ),
    "earnings": DatasetSpec(
        "earnings",
        ["company_id", "ticker", "earnings_date"],
        ["earnings_date"],
        ["eps_surprise_pct"],
    ),
}


SAFE_MODE_FUNDAMENTAL_COLUMNS = [
    "ticker",
    "date",
    "revenue",
    "ebitda",
    "net_income",
    "debt",
    "cash",
    "roe",
]


def expected_dataset_examples(dataset_name: str) -> List[str]:
    return example_csv_format(dataset_name).split(",") if dataset_name in CANONICAL_SCHEMAS else ["company_id", "ticker", "earnings_date", "eps_surprise_pct"]


def find_missing_required_files(input_dir: Path, config: SystemConfig) -> List[MissingFileInfo]:
    missing: List[MissingFileInfo] = []
    for dataset_name, expected_fragment in config.required_files.items():
        path = find_file(input_dir, expected_fragment)
        if path is None:
            missing.append(
                MissingFileInfo(
                    dataset_name=dataset_name,
                    expected_fragment=expected_fragment,
                    example_columns=expected_dataset_examples(dataset_name),
                )
            )
    return missing


def create_safe_mode_fundamentals(logger) -> pd.DataFrame:
    logger.warning("DUMMY DATA USED - NOT FOR LIVE TRADING: fundamentals dataset replaced with safe-mode placeholder")
    frame = pd.DataFrame(
        [
            {
                "company_id": "DUMMY",
                "ticker": "DUMMY",
                "report_date": pd.Timestamp("1900-01-01"),
                "date": pd.NaT,
                "revenue": 0.0,
                "ebitda": 0.0,
                "net_income": 0.0,
                "debt": 0.0,
                "cash": 0.0,
                "roe": 0.0,
                "safe_mode_dummy": True,
            }
        ]
    )
    for column in ["report_date", "date"]:
        frame[column] = coerce_datetime(frame[column])
    for column in ["revenue", "ebitda", "net_income", "debt", "cash", "roe"]:
        frame[column] = coerce_numeric(frame[column])
    return frame


def standardize_columns(frame: pd.DataFrame, config: SystemConfig, use_aliases: bool = True) -> pd.DataFrame:
    renamed = frame.copy()
    renamed.columns = [column.lower().strip() for column in renamed.columns]
    if not use_aliases:
        return renamed
    normalized = {column.lower().strip(): column for column in renamed.columns}
    rename_map = {}
    for standard_name, aliases in config.column_aliases.items():
        for alias in aliases:
            original = normalized.get(alias.lower())
            if original:
                rename_map[original] = standard_name
                break
    standardized = renamed.rename(columns=rename_map)
    if "report_date" in standardized.columns and "filing_date" not in standardized.columns:
        standardized["filing_date"] = standardized["report_date"]
    if "estimate_date" in standardized.columns and "snapshot_date" not in standardized.columns:
        standardized["snapshot_date"] = standardized["estimate_date"]
    return standardized


def validate_canonical_dataset(dataset_name: str, frame: pd.DataFrame, logger) -> pd.DataFrame:
    spec = DATASET_SPECS[dataset_name]
    if frame.empty:
        raise ValueError(f"{dataset_name} file is empty after schema normalization")
    missing = [column for column in spec.required_columns if column not in frame.columns]
    if missing:
        expected = ", ".join(spec.required_columns)
        example = example_csv_format(dataset_name)
        raise ValueError(
            f"{dataset_name} missing required columns after normalization. "
            f"Expected schema: [{expected}]. Missing: {missing}. Example CSV header: {example}"
        )

    for column in spec.date_columns:
        if column in frame.columns:
            frame[column] = coerce_datetime(frame[column])
    for column in spec.numeric_columns:
        if column in frame.columns:
            frame[column] = coerce_numeric(frame[column])

    duplicate_rows = frame.duplicated().sum()
    if duplicate_rows:
        logger.warning("%s contains %s duplicate full rows", dataset_name, duplicate_rows)
        frame = frame.drop_duplicates()

    bad_dates = {
        column: int(frame[column].isna().sum())
        for column in spec.date_columns
        if column in frame.columns and frame[column].isna().any()
    }
    if bad_dates:
        logger.warning("%s contains invalid dates: %s", dataset_name, bad_dates)

    return frame


def load_optional_dataset(dataset_name: str, input_dir: Path, config: SystemConfig, logger) -> pd.DataFrame:
    spec = DATASET_SPECS[dataset_name]
    path = find_file(input_dir, config.optional_files[dataset_name])
    if path is None:
        logger.warning("Optional %s file not found in %s", dataset_name, input_dir)
        return pd.DataFrame(columns=spec.required_columns + spec.date_columns + spec.numeric_columns)

    logger.info("Loading optional %s from %s", dataset_name, path.name)
    frame = standardize_columns(load_tabular_file(path), config)
    if frame.empty:
        logger.warning("Optional %s file is empty: %s", dataset_name, path.name)
        return pd.DataFrame(columns=frame.columns)

    missing = [column for column in spec.required_columns if column not in frame.columns]
    if missing:
        logger.warning("Optional %s missing required columns %s; ignoring dataset", dataset_name, missing)
        return pd.DataFrame(columns=spec.required_columns + spec.date_columns + spec.numeric_columns)

    for column in spec.date_columns:
        if column in frame.columns:
            frame[column] = coerce_datetime(frame[column])
    for column in spec.numeric_columns:
        if column in frame.columns:
            frame[column] = coerce_numeric(frame[column])
    return frame.drop_duplicates()
