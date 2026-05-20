"""Regenerate DDI concept-aware heatmaps with spatial concept salience."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ss_virulex.config import DEFAULT_DERMATOLOGY_CONCEPTS, ddi_layout_for_run
from ss_virulex.ddi_experiment import _generate_ddi_heatmaps
from ss_virulex.schemas import BASE_COLUMNS, MED_MICN_PREDICTION_COLUMN, SVIS_PREDICTION_COLUMN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate DDI SS-VIRULEX spatial concept heatmaps.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default=None, help="Structured DDI run name. Defaults to outputs/ss_virulex_ddi/LATEST_RUN.txt.")
    parser.add_argument("--fused-csv", type=Path)
    parser.add_argument("--selected-csv", type=Path)
    parser.add_argument("--predictions-csv", type=Path)
    parser.add_argument("--concept-model-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-heatmap-cases-per-group", type=int, default=5)
    parser.add_argument("--concepts", default="", help="Comma-separated concept names. Defaults to DDI/SkinCon concepts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layout = ddi_layout_for_run(args.outputs_dir, args.run_name)
    fused_csv = args.fused_csv or layout.fusion / "fused_features_ddi.csv"
    selected_csv = args.selected_csv or layout.zfmis / "selected_features_ddi.csv"
    predictions_csv = args.predictions_csv or layout.final_predictions / "predictions_ddi.csv"
    concept_model_dir = args.concept_model_dir or layout.concept_model
    output_dir = args.output_dir or layout.heatmaps
    fused = pd.read_csv(fused_csv, dtype={"image_id": str})
    selected = pd.read_csv(selected_csv, dtype={"image_id": str})
    predictions = pd.read_csv(predictions_csv, dtype={"image_id": str})
    concept_names = _parse_concepts(args.concepts)

    tree, fused_features, label_encoder = _train_fused_tree_for_rules(selected)
    manifest = _generate_ddi_heatmaps(
        fused=fused,
        predictions=predictions,
        fused_tree=tree,
        fused_features=fused_features,
        label_encoder=label_encoder,
        output_dir=output_dir,
        max_cases_per_group=args.max_heatmap_cases_per_group,
        concept_model_dir=concept_model_dir,
        concept_names=concept_names,
        image_size=args.image_size,
        spatial_concept_salience=True,
    )
    print("Spatial DDI heatmaps written to:", output_dir)
    print("Heatmap cases:", len(manifest))
    if "salience_method" in manifest.columns:
        print("Salience methods:", manifest["salience_method"].value_counts().to_dict())


def _train_fused_tree_for_rules(selected: pd.DataFrame):
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(selected["true_label"].astype(str))
    split = selected["split"].astype(str).str.lower()
    train_idx = selected.index[split.isin(["train", "training", "val", "valid", "validation"])]
    feature_cols = [
        col
        for col in selected.columns
        if col not in set(BASE_COLUMNS + ["split", SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN])
    ]
    feature_cols = [col for col in feature_cols if col != "true_label"]
    X = selected[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=4,
        random_state=42,
    )
    tree.fit(X.loc[train_idx], y[train_idx])
    return tree, feature_cols, label_encoder


def _parse_concepts(raw: str) -> list[str]:
    if not raw.strip():
        return list(DEFAULT_DERMATOLOGY_CONCEPTS)
    return [item.strip() for item in raw.split(",") if item.strip()]


if __name__ == "__main__":
    main()
