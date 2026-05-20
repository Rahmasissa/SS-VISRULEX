"""Fusion logic for the SS-VIRULEX intermediate feature table."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .schemas import (
    BASE_COLUMNS,
    MED_MICN_PREDICTION_COLUMN,
    STAT_FEATURES_26,
    SVIS_PREDICTION_COLUMN,
    concept_label_columns,
    concept_score_columns,
    normalize_image_path,
    stat_feature_columns,
)


def choose_join_key(svis: pd.DataFrame, med: pd.DataFrame, requested: str = "auto") -> str:
    """Choose image_id or image_path for joining baseline outputs."""
    if requested != "auto":
        return requested

    if "image_id" in svis.columns and "image_id" in med.columns:
        left = set(svis["image_id"].dropna().astype(str))
        right = set(med["image_id"].dropna().astype(str))
        if left.intersection(right):
            return "image_id"

    if "image_path" in svis.columns and "image_path" in med.columns:
        left = set(svis["image_path"].dropna().map(normalize_image_path))
        right = set(med["image_path"].dropna().map(normalize_image_path))
        if left.intersection(right):
            return "image_path"

    # Fall back to image_id so a mismatch is explicit in the merged result.
    return "image_id"


def fuse_baseline_outputs(
    svis_csv: str | Path,
    med_micn_csv: str | Path,
    output_csv: str | Path,
    join_on: str = "auto",
    how: str = "inner",
) -> pd.DataFrame:
    """Join SVIS-RULEX statistical outputs and Med-MICN concept outputs."""
    svis = pd.read_csv(svis_csv)
    med = pd.read_csv(med_micn_csv)
    for df in [svis, med]:
        if "image_path" in df.columns:
            df["image_path"] = df["image_path"].map(normalize_image_path)
        if "image_id" in df.columns:
            df["image_id"] = df["image_id"].astype(str)

    join_key = choose_join_key(svis, med, requested=join_on)
    merged = svis.merge(med, on=join_key, how=how, suffixes=("_svis", "_medmicn"))
    merged = _coalesce_identity_columns(merged, join_key)
    merged = _coalesce_label_columns(merged)
    merged = _coalesce_split_columns(merged)
    merged = _order_fused_columns(merged)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_csv, index=False)
    return merged


def _coalesce_identity_columns(df: pd.DataFrame, join_key: str) -> pd.DataFrame:
    result = df.copy()
    for base in ["image_id", "image_path"]:
        if base == join_key and base in result.columns:
            continue
        svis_col = f"{base}_svis"
        med_col = f"{base}_medmicn"
        if base not in result.columns:
            if svis_col in result.columns and med_col in result.columns:
                result[base] = result[svis_col].combine_first(result[med_col])
            elif svis_col in result.columns:
                result[base] = result[svis_col]
            elif med_col in result.columns:
                result[base] = result[med_col]
    drop_cols = [
        col
        for col in [
            "image_id_svis",
            "image_id_medmicn",
            "image_path_svis",
            "image_path_medmicn",
        ]
        if col in result.columns
    ]
    return result.drop(columns=drop_cols, errors="ignore")


def _coalesce_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    candidates = [col for col in ["true_label", "true_label_svis", "true_label_medmicn", "label"] if col in result.columns]
    if candidates:
        label = result[candidates[0]]
        for col in candidates[1:]:
            label = label.combine_first(result[col])
        result["true_label"] = label
    return result.drop(columns=[col for col in ["true_label_svis", "true_label_medmicn", "label"] if col in result.columns])


def _coalesce_split_columns(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    candidates = [col for col in ["split", "split_svis", "split_medmicn"] if col in result.columns]
    if candidates:
        split = result[candidates[0]]
        for col in candidates[1:]:
            split = split.combine_first(result[col])
        result["split"] = split
    return result.drop(columns=[col for col in ["split_svis", "split_medmicn"] if col in result.columns])


def _order_fused_columns(df: pd.DataFrame) -> pd.DataFrame:
    stat_cols = [col for col in STAT_FEATURES_26 if col in df.columns]
    stat_cols += [col for col in stat_feature_columns(df.columns) if col not in stat_cols]
    score_cols = concept_score_columns(df.columns)
    label_cols = concept_label_columns(df.columns)
    preferred = (
        BASE_COLUMNS
        + stat_cols
        + score_cols
        + label_cols
        + [SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN, "sfmov_heatmap_path", "concept_heatmap_path", "neural_symbolic_rule", "split"]
    )
    ordered = [col for col in preferred if col in df.columns]
    rest = [col for col in df.columns if col not in ordered]
    return df[ordered + rest]
