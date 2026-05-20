"""Column schemas and naming helpers for SS-VIRULEX.

The original projects use different naming conventions.  This module keeps the
integration table thesis-friendly and readable:

- statistical features use ``stat_*`` names;
- concept scores use ``concept_<name>_score``;
- binary concept labels use ``concept_<name>_label``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable


BASE_COLUMNS = [
    "image_id",
    "image_path",
    "true_label",
]

SVIS_PREDICTION_COLUMN = "predicted_label_svis"
MED_MICN_PREDICTION_COLUMN = "predicted_label_medmicn"


STAT_FEATURE_COLUMN_MAP = {
    "mean": "stat_mean",
    "std_dev": "stat_std",
    "std": "stat_std",
    "variance": "stat_variance",
    "var": "stat_variance",
    "median": "stat_median",
    "range": "stat_range",
    "skewness": "stat_skewness",
    "skew": "stat_skewness",
    "kurtosis": "stat_kurtosis",
    "kurt": "stat_kurtosis",
    "entropy": "stat_entropy",
    "energy": "stat_energy",
    "contrast": "stat_contrast",
    "mean_abs_dev": "stat_mean_abs_dev",
    "mad": "stat_mean_abs_dev",
    "min_value": "stat_min",
    "min": "stat_min",
    "max_value": "stat_max",
    "max": "stat_max",
    "iqr": "stat_iqr",
    "percentile_25": "stat_percentile_25",
    "p25": "stat_percentile_25",
    "percentile_50": "stat_percentile_50",
    "p50": "stat_percentile_50",
    "percentile_75": "stat_percentile_75",
    "p75": "stat_percentile_75",
    "signal_to_noise": "stat_snr",
    "snr": "stat_snr",
    "coef_of_var": "stat_cv",
    "coefficient_of_variation": "stat_cv",
    "cv": "stat_cv",
    "autocorrelation": "stat_autocorrelation",
    "shannon_entropy": "stat_shannon_entropy",
    "root_mean_square": "stat_root_mean_square",
    "rms": "stat_root_mean_square",
    "harmonic_mean": "stat_harmonic_mean",
    "geometric_mean": "stat_geometric_mean",
    "std_error_mean": "stat_std_error_mean",
    "sem": "stat_std_error_mean",
    "median_abs_dev": "stat_median_abs_dev",
}


STAT_FEATURES_26 = [
    "stat_mean",
    "stat_std",
    "stat_variance",
    "stat_median",
    "stat_range",
    "stat_skewness",
    "stat_kurtosis",
    "stat_entropy",
    "stat_energy",
    "stat_contrast",
    "stat_mean_abs_dev",
    "stat_min",
    "stat_max",
    "stat_iqr",
    "stat_percentile_25",
    "stat_percentile_50",
    "stat_percentile_75",
    "stat_snr",
    "stat_cv",
    "stat_autocorrelation",
    "stat_shannon_entropy",
    "stat_root_mean_square",
    "stat_harmonic_mean",
    "stat_geometric_mean",
    "stat_std_error_mean",
    "stat_median_abs_dev",
]


def clean_name(name: object) -> str:
    """Convert a clinical concept or feature name into a stable column token."""
    text = str(name).strip()
    text = text.replace("/", "_").replace("-", "_")
    text = re.sub(r"[^0-9A-Za-z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "unnamed"


def stat_column_name(raw_name: str) -> str:
    """Return canonical statistical feature column name."""
    key = clean_name(raw_name).lower()
    return STAT_FEATURE_COLUMN_MAP.get(key, f"stat_{clean_name(raw_name)}")


def concept_score_column(concept_name: str) -> str:
    return f"concept_{clean_name(concept_name)}_score"


def concept_label_column(concept_name: str) -> str:
    return f"concept_{clean_name(concept_name)}_label"


def concept_name_from_score_column(column: str) -> str:
    if column.startswith("concept_") and column.endswith("_score"):
        return column[len("concept_") : -len("_score")]
    return clean_name(column)


def infer_image_id(image_path: object, fallback: str) -> str:
    """Create a stable image id from a path when available."""
    if image_path is None:
        return fallback
    text = str(image_path).strip()
    if not text or text.lower() == "nan":
        return fallback
    return Path(text).stem


def normalize_image_path(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("\\", "/").strip()


def ordered_unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def stat_feature_columns(columns: Iterable[str]) -> list[str]:
    return [col for col in columns if col in STAT_FEATURES_26 or col.startswith("stat_")]


def concept_score_columns(columns: Iterable[str]) -> list[str]:
    return [col for col in columns if col.startswith("concept_") and col.endswith("_score")]


def concept_label_columns(columns: Iterable[str]) -> list[str]:
    return [col for col in columns if col.startswith("concept_") and col.endswith("_label")]


def feature_type(column: str) -> str:
    if column.startswith("stat_"):
        return "statistical"
    if column.startswith("concept_") and column.endswith("_score"):
        return "concept_score"
    if column.startswith("concept_") and column.endswith("_label"):
        return "concept_label"
    return "other"
