"""Med-MICN baseline export helpers.

The current Med-MICN implementation returns concept labels from metadata and
concept scores from the neural concept encoder during training.  This module
supports both practical integration modes:

1. normalize a precomputed Med-MICN concept-output CSV;
2. export labels from ``ddi_metadata_concept.csv`` and use them as score
   proxies when trained concept-score files are not yet available.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .schemas import (
    BASE_COLUMNS,
    MED_MICN_PREDICTION_COLUMN,
    concept_label_column,
    concept_score_column,
    infer_image_id,
    normalize_image_path,
    ordered_unique,
)


def normalize_concept_outputs(
    df: pd.DataFrame,
    concept_names: Sequence[str] | None = None,
    image_path_column: str = "image_path",
    image_id_column: str = "image_id",
    label_column: str = "true_label",
    prediction_column: str | None = None,
) -> pd.DataFrame:
    """Normalize a precomputed Med-MICN output table into SS-VIRULEX schema."""
    result = pd.DataFrame()
    if image_path_column in df.columns:
        result["image_path"] = df[image_path_column].map(normalize_image_path)
    else:
        result["image_path"] = ""

    if image_id_column in df.columns:
        result["image_id"] = df[image_id_column].astype(str)
    else:
        result["image_id"] = [
            infer_image_id(path, f"medmicn_{idx:06d}") for idx, path in enumerate(result["image_path"])
        ]

    if label_column in df.columns:
        result["true_label"] = df[label_column]
    elif "label" in df.columns:
        result["true_label"] = df["label"]
    else:
        result["true_label"] = pd.NA

    if prediction_column and prediction_column in df.columns:
        result[MED_MICN_PREDICTION_COLUMN] = df[prediction_column]
    elif MED_MICN_PREDICTION_COLUMN in df.columns:
        result[MED_MICN_PREDICTION_COLUMN] = df[MED_MICN_PREDICTION_COLUMN]
    else:
        result[MED_MICN_PREDICTION_COLUMN] = pd.NA

    detected_concepts = list(concept_names or [])
    for column in df.columns:
        if column.startswith("concept_") and (column.endswith("_score") or column.endswith("_label")):
            result[column] = df[column]
            concept = column[len("concept_") :].rsplit("_", 1)[0]
            detected_concepts.append(concept)

    for concept in ordered_unique(detected_concepts):
        score_col = concept_score_column(concept)
        label_col = concept_label_column(concept)
        raw_candidates = [concept, concept.replace("_", " ")]
        if score_col not in result.columns:
            for candidate in raw_candidates:
                if f"{candidate}_score" in df.columns:
                    result[score_col] = df[f"{candidate}_score"]
                    break
        if label_col not in result.columns:
            for candidate in raw_candidates:
                if candidate in df.columns:
                    result[label_col] = df[candidate]
                    break
                if f"{candidate}_label" in df.columns:
                    result[label_col] = df[f"{candidate}_label"]
                    break
        if score_col not in result.columns and label_col in result.columns:
            # The current local Med-MICN files do not save c_pred scores.  A
            # binary label proxy lets the fusion and rule layers run until
            # trained score exports are available.
            result[score_col] = pd.to_numeric(result[label_col], errors="coerce")
        if label_col not in result.columns and score_col in result.columns:
            result[label_col] = (pd.to_numeric(result[score_col], errors="coerce") >= 0.5).astype(int)

    for optional in ["concept_heatmap_path", "neural_symbolic_rule"]:
        if optional in df.columns:
            result[optional] = df[optional]
        elif optional not in result.columns:
            result[optional] = pd.NA

    return _order_medmicn_columns(result)


def export_med_micn_from_precomputed_csv(
    input_csv: str | Path,
    output_csv: str | Path,
    concept_names: Sequence[str] | None = None,
    image_path_column: str = "image_path",
    image_id_column: str = "image_id",
    label_column: str = "true_label",
    prediction_column: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    result = normalize_concept_outputs(
        df,
        concept_names=concept_names,
        image_path_column=image_path_column,
        image_id_column=image_id_column,
        label_column=label_column,
        prediction_column=prediction_column,
    )
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def export_med_micn_from_metadata(
    metadata_csv: str | Path,
    output_csv: str | Path,
    concept_names: Sequence[str],
    image_root: str | Path | None = None,
    image_file_column: str = "DDI_file",
    label_column: str = "malignant",
    scores_from_labels: bool = True,
) -> pd.DataFrame:
    """Export concept labels from DDI metadata.

    Use ``scores_from_labels=True`` as a bootstrapping mode when Med-MICN has
    not yet saved continuous ``c_pred`` values.  Once model scores are exported,
    pass them through ``export_med_micn_from_precomputed_csv`` instead.
    """
    metadata = pd.read_csv(metadata_csv)
    image_root_path = Path(image_root) if image_root else None
    result = pd.DataFrame()

    if image_file_column in metadata.columns:
        file_names = metadata[image_file_column].astype(str)
        if image_root_path:
            result["image_path"] = [normalize_image_path(image_root_path / name) for name in file_names]
        else:
            result["image_path"] = file_names.map(normalize_image_path)
        result["image_id"] = [Path(name).stem for name in file_names]
    else:
        result["image_path"] = ""
        result["image_id"] = [f"medmicn_{idx:06d}" for idx in range(len(metadata))]

    if label_column in metadata.columns:
        result["true_label"] = metadata[label_column]
    elif "malignancy(malig=1)" in metadata.columns:
        result["true_label"] = metadata["malignancy(malig=1)"].astype(int)
    else:
        result["true_label"] = pd.NA

    result[MED_MICN_PREDICTION_COLUMN] = pd.NA
    for concept in concept_names:
        label_col = concept_label_column(concept)
        score_col = concept_score_column(concept)
        if concept in metadata.columns:
            labels = pd.to_numeric(metadata[concept], errors="coerce").fillna(0).astype(int)
        else:
            labels = pd.Series(np.zeros(len(metadata), dtype=int))
        result[label_col] = labels
        result[score_col] = labels.astype(float) if scores_from_labels else pd.NA

    result["concept_heatmap_path"] = pd.NA
    result["neural_symbolic_rule"] = pd.NA
    result = _order_medmicn_columns(result)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def _order_medmicn_columns(df: pd.DataFrame) -> pd.DataFrame:
    score_cols = sorted([col for col in df.columns if col.startswith("concept_") and col.endswith("_score")])
    label_cols = sorted([col for col in df.columns if col.startswith("concept_") and col.endswith("_label")])
    preferred = (
        BASE_COLUMNS
        + [MED_MICN_PREDICTION_COLUMN]
        + score_cols
        + label_cols
        + ["concept_heatmap_path", "neural_symbolic_rule", "split"]
    )
    ordered = [col for col in preferred if col in df.columns]
    rest = [col for col in df.columns if col not in ordered]
    return df[ordered + rest]
