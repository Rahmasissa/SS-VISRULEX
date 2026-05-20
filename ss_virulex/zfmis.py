"""Augmented ZFMIS over statistical features plus concept scores."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

from .schemas import (
    BASE_COLUMNS,
    MED_MICN_PREDICTION_COLUMN,
    SVIS_PREDICTION_COLUMN,
    concept_score_columns,
    feature_type,
    stat_feature_columns,
)


def candidate_feature_columns(df: pd.DataFrame) -> list[str]:
    """Use the SS-VIRULEX feature pool: statistical features + concept scores."""
    return stat_feature_columns(df.columns) + concept_score_columns(df.columns)


def zero_fraction(series: pd.Series) -> float:
    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0)
    return float((numeric == 0).mean())


def run_augmented_zfmis(
    fused_features: str | Path | pd.DataFrame,
    output_dir: str | Path,
    top_k: int = 12,
    label_column: str = "true_label",
    zero_fraction_threshold: float = 0.5,
    ranking_filename: str = "zfmis_ranking.csv",
    selected_filename: str = "selected_features.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank and select features from ``[statistical_26 + concept_scores_m]``."""
    df = pd.read_csv(fused_features) if not isinstance(fused_features, pd.DataFrame) else fused_features.copy()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    candidates = candidate_feature_columns(df)
    if label_column not in df.columns:
        raise ValueError(f"Missing label column '{label_column}' in fused feature table.")
    if not candidates:
        raise ValueError("No statistical or concept score feature columns found for augmented ZFMIS.")

    zero_rows = [{"feature": col, "zero_fraction": zero_fraction(df[col])} for col in candidates]
    zero_df = pd.DataFrame(zero_rows)
    kept_features = zero_df.loc[zero_df["zero_fraction"] <= zero_fraction_threshold, "feature"].tolist()
    if not kept_features:
        kept_features = candidates

    X = df[kept_features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y_raw = df[label_column].fillna("unknown")
    y = LabelEncoder().fit_transform(y_raw.astype(str))

    if len(set(y)) < 2:
        mi_scores = np.zeros(len(kept_features), dtype=float)
    else:
        mi_scores = mutual_info_classif(X, y, discrete_features=False, random_state=0)

    ranking = pd.DataFrame(
        {
            "feature": kept_features,
            "feature_type": [feature_type(col) for col in kept_features],
            "zero_fraction": [zero_fraction(df[col]) for col in kept_features],
            "mutual_info_score": mi_scores,
        }
    ).sort_values(["mutual_info_score", "feature"], ascending=[False, True])
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    selected = ranking.head(min(top_k, len(ranking)))["feature"].tolist()
    ranking["selected"] = ranking["feature"].isin(selected)

    id_columns = [col for col in BASE_COLUMNS + ["split", SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN] if col in df.columns]
    selected_df = df[id_columns + selected].copy()

    ranking.to_csv(output_path / ranking_filename, index=False)
    selected_df.to_csv(output_path / selected_filename, index=False)
    return ranking, selected_df
