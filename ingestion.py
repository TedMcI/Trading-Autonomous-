from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import SystemConfig
from .schema import CANONICAL_SCHEMAS, example_csv_format, normalize_to_canonical_schema
from .validation import (
    MissingFileInfo,
    create_safe_mode_fundamentals,
    find_missing_required_files,
    load_optional_dataset,
    standardize_columns,
    validate_canonical_dataset,
)
from .utils import find_file, load_tabular_file


@dataclass(slots=True)
class IngestionStatus:
    datasets: Dict[str, pd.DataFrame]
    missing_required: List[MissingFileInfo]
    safe_mode_used: bool
    can_continue: bool
    stop_reason: str | None


def format_missing_files_message(missing_required: List[MissingFileInfo]) -> str:
    if not missing_required:
        return ""
    lines = ["Missing required Capital IQ input files detected:"]
    for item in missing_required:
        example = ", ".join(item.example_columns) if item.example_columns else "n/a"
        lines.append(
            f"- {item.dataset_name}: expected a file name containing '{item.expected_fragment}'"
        )
        lines.append(f"  Example columns: {example}")
    return "\n".join(lines)


def format_schema_error_message(dataset_name: str, missing_columns: List[str], expected_schema: List[str]) -> str:
    expected = ", ".join(expected_schema)
    example = example_csv_format(dataset_name)
    missing = ", ".join(missing_columns)
    lines = [
        f"Schema mismatch for dataset '{dataset_name}'",
        f"Expected schema: {expected}",
        f"Missing columns after normalization: {missing}",
        f"Example CSV header: {example}",
    ]
    return "\n".join(lines)


def load_raw_dataset(dataset_name: str, input_dir: Path, config: SystemConfig, logger) -> pd.DataFrame:
    path = find_file(input_dir, config.required_files[dataset_name])
    if path is None:
        raise FileNotFoundError(f"Missing required {dataset_name} file in {input_dir}")
    logger.info("Loading %s from %s", dataset_name, path.name)
    return standardize_columns(load_tabular_file(path), config, use_aliases=False)


def normalize_and_validate_dataset(dataset_name: str, raw_frame: pd.DataFrame, logger) -> pd.DataFrame:
    normalized = normalize_to_canonical_schema(dataset_name, raw_frame)
    if normalized.auto_corrected:
        logger.warning("Schema auto-corrected using alias mapping for %s", dataset_name)
    if normalized.dropped_columns:
        logger.info("Dropped unknown columns for %s: %s", dataset_name, normalized.dropped_columns)
    if normalized.missing_columns:
        raise ValueError(
            format_schema_error_message(
                dataset_name,
                normalized.missing_columns,
                CANONICAL_SCHEMAS[dataset_name]["required"],
            )
        )
    return validate_canonical_dataset(dataset_name, normalized.frame, logger)


def load_all_datasets(config: SystemConfig, logger) -> IngestionStatus:
    missing_required = find_missing_required_files(config.input_dir, config)
    missing_names = {item.dataset_name for item in missing_required}
    safe_mode_used = False
    datasets: Dict[str, pd.DataFrame] = {}
    stop_reason = None

    if missing_required:
        logger.error(format_missing_files_message(missing_required))

    for dataset_name in config.required_files:
        if dataset_name == "fundamentals" and dataset_name in missing_names:
            datasets[dataset_name] = create_safe_mode_fundamentals(logger)
            safe_mode_used = True
            continue
        if dataset_name in missing_names:
            continue
        raw_frame = load_raw_dataset(dataset_name, config.input_dir, config, logger)
        datasets[dataset_name] = normalize_and_validate_dataset(dataset_name, raw_frame, logger)

    for dataset_name in config.optional_files:
        datasets[dataset_name] = load_optional_dataset(dataset_name, config.input_dir, config, logger)

    can_continue = len(missing_required) == 0
    if safe_mode_used:
        stop_reason = "Cannot proceed with dummy fundamentals for alignment stage"
        logger.warning(stop_reason)
        can_continue = False
    elif missing_required:
        stop_reason = "One or more required datasets are missing"
    return IngestionStatus(
        datasets=datasets,
        missing_required=missing_required,
        safe_mode_used=safe_mode_used,
        can_continue=can_continue,
        stop_reason=stop_reason,
    )
