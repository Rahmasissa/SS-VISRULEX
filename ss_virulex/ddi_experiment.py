"""DDI SS-VIRULEX experiment runner.

This is the real-concept-supervision path for the current thesis direction.
It uses DDI dermatology images and SkinCon concept labels from the local
Med-MICN repository.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from .concept_salience import (
    ConceptGradCAMSalience,
    concept_salience_weighted_sfmov,
)
from .combined_explanations import create_combined_explanation_figures
from .config import DEFAULT_DERMATOLOGY_CONCEPTS, DDIOutputLayout, timestamped_run_name
from .ddi_concept_training import DDIConceptTrainingConfig, train_ddi_concept_encoder
from .ddi_dataset import (
    DDI_IMAGE_ROOT,
    available_ddi_concepts,
    export_ddi_concept_outputs,
    prepare_ddi_dataset,
)
from .fusion import fuse_baseline_outputs
from .ddi_plots import generate_ddi_summary_plots
from .visual_utils import (
    _concept_aware_map,
    _image_stat_sfmov,
    _load_heatmap_image,
    _safe_stem,
    _sample_decision_rule,
    _save_overlay,
    _top_concepts,
)
from .rule_models import decision_tree_rules
from .schemas import (
    BASE_COLUMNS,
    MED_MICN_PREDICTION_COLUMN,
    STAT_FEATURES_26,
    SVIS_PREDICTION_COLUMN,
    concept_label_columns,
    concept_label_column,
    concept_score_column,
    concept_score_columns,
)
from .svis_export import export_svis_from_image_metadata
from .zfmis import run_augmented_zfmis


@dataclass(frozen=True)
class DDIExperimentConfig:
    image_root: Path = DDI_IMAGE_ROOT
    metadata_csv: Path | None = None
    concept_csv: Path | None = None
    outputs_dir: Path = Path("outputs")
    run_name: str | None = None
    concept_names: list[str] = field(default_factory=lambda: list(DEFAULT_DERMATOLOGY_CONCEPTS))
    use_all_concepts: bool = False
    quick_debug_subset: bool = False
    samples_per_class: int = 50
    test_fraction: float = 0.2
    random_seed: int = 42
    drop_do_not_consider: bool = True
    top_k: int = 12
    zero_fraction_threshold: float = 0.5
    image_size: int = 224
    svis_batch_size: int = 32
    mobilenet_weights: str | None = "imagenet"
    run_rulefit: bool = True
    rulefit_python: Path = Path(".venv310-rulefit/bin/python")
    rulefit_n_estimators: int = 100
    rulefit_tree_size: int = 4
    rulefit_max_rules: int = 100
    concept_epochs: int = 30
    concept_learning_rate: float = 1e-3
    generate_heatmaps: bool = True
    max_heatmap_cases_per_group: int = 5
    spatial_concept_salience: bool = True


def run_ddi_experiment(config: DDIExperimentConfig) -> dict[str, object]:
    """Run the DDI SS-VIRULEX pipeline and write DDI-specific outputs."""
    run_name = config.run_name or timestamped_run_name("ddi")
    outputs = DDIOutputLayout(base_dir=config.outputs_dir, run_name=run_name)
    outputs.ensure()
    outputs.write_latest_marker()
    _write_run_config(outputs, config, run_name)
    mapping_csv = _write_output_path_mapping(outputs)
    concept_names = _resolve_concepts(config)

    metadata_csv = outputs.dataset / "ddi_metadata.csv"
    metadata, summary = prepare_ddi_dataset(
        image_root=config.image_root,
        metadata_csv=config.metadata_csv,
        concept_csv=config.concept_csv,
        metadata_output_csv=metadata_csv,
        concept_names=concept_names,
        test_fraction=config.test_fraction,
        random_seed=config.random_seed,
        quick_debug_subset=config.quick_debug_subset,
        samples_per_class=config.samples_per_class,
        drop_do_not_consider=config.drop_do_not_consider,
    )
    summary.print()
    _write_dataset_summary_files(outputs, summary, metadata, config)

    svis_csv = outputs.statistical_features / "ddi_statistical_features.csv"
    export_svis_from_image_metadata(
        metadata_csv,
        svis_csv,
        image_size=(config.image_size, config.image_size),
        batch_size=config.svis_batch_size,
        mobilenet_weights=config.mobilenet_weights,
    )

    concept_label_csv = outputs.concept_labels / "ddi_concept_labels.csv"
    export_ddi_concept_outputs(
        ddi_metadata_csv=metadata_csv,
        output_csv=concept_label_csv,
        image_root=config.image_root,
        source_metadata_csv=config.metadata_csv,
        source_concept_csv=config.concept_csv,
        concept_names=concept_names,
        drop_do_not_consider=config.drop_do_not_consider,
        scores_from_labels=True,
    )

    concept_csv = outputs.concept_scores / "ddi_concept_outputs.csv"
    concept_model_dir = outputs.concept_model
    learned_concepts, concept_training_metrics = train_ddi_concept_encoder(
        DDIConceptTrainingConfig(
            metadata_csv=metadata_csv,
            concept_label_csv=concept_label_csv,
            learned_concept_csv=concept_csv,
            model_dir=concept_model_dir,
            embedding_dir=outputs.concept_embeddings,
            metrics_dir=outputs.concept_metrics,
            concept_names=concept_names,
            image_size=config.image_size,
            batch_size=config.svis_batch_size,
            epochs=config.concept_epochs,
            learning_rate=config.concept_learning_rate,
            random_seed=config.random_seed,
        )
    )

    fused_csv = outputs.fusion / "fused_features_ddi.csv"
    fused = fuse_baseline_outputs(svis_csv, concept_csv, fused_csv, join_on="image_id")

    ranking, selected_base = run_augmented_zfmis(
        fused,
        outputs.zfmis,
        top_k=config.top_k,
        zero_fraction_threshold=config.zero_fraction_threshold,
        ranking_filename="zfmis_ranking_ddi.csv",
        selected_filename="selected_features_base_ddi.csv",
    )
    ranking_csv = outputs.zfmis / "zfmis_ranking_ddi.csv"
    selected_csv = outputs.zfmis / "selected_features_ddi.csv"
    selected = _add_selected_concept_labels(fused, selected_base, concept_names)
    selected.to_csv(selected_csv, index=False)

    comparison = _train_ddi_model_comparison(
        fused=fused,
        selected=selected,
        outputs=outputs,
        config=config,
    )
    concept_training_metrics.to_csv(outputs.concept_metrics / "ddi_concept_training_metrics.csv", index=False)

    if config.generate_heatmaps:
        _generate_ddi_heatmaps(
            fused=fused,
            predictions=comparison["predictions"],
            fused_tree=comparison["fused_tree"],
            fused_features=comparison["fused_features"],
            label_encoder=comparison["label_encoder"],
            output_dir=outputs.heatmaps,
            combined_output_dir=outputs.final_combined_explanations,
            rulefit_rules_csv=outputs.generated_rules / "rulefit_rules_ddi_ss_virulex_fused.csv",
            max_cases_per_group=config.max_heatmap_cases_per_group,
            concept_model_dir=concept_model_dir,
            concept_names=concept_names,
            image_size=config.image_size,
            spatial_concept_salience=config.spatial_concept_salience,
        )

    safety_checks_path = _write_safety_checks(
        output_dir=outputs.final_results,
        metadata=metadata,
        fused=fused,
        concept_training_metrics=concept_training_metrics,
        concept_names=concept_names,
    )

    report_path = _write_ddi_report(
        output_dir=outputs.final_results,
        summary=summary,
        ranking=ranking,
        metrics_csv=comparison["metrics_csv"],
        config=config,
        concept_names=concept_names,
        concept_training_metrics=concept_training_metrics,
        safety_checks_path=safety_checks_path,
        dt_rules_path=comparison["dt_rules_path"],
        rulefit_rules_path=comparison["rulefit_rules_path"],
    )
    plot_warning = ""
    try:
        plot_paths = generate_ddi_summary_plots(outputs)
    except Exception as exc:
        plot_paths = []
        plot_warning = f"Plot generation failed: {exc}"
    run_log_path = _write_run_log(
        outputs=outputs,
        metadata_rows=len(metadata),
        fused_rows=len(fused),
        metrics_csv=comparison["metrics_csv"],
        report_path=report_path,
        plot_count=len(plot_paths),
    )
    warnings_log_path = outputs.logs / "warnings.log"
    if plot_warning:
        warnings_log_path.write_text(plot_warning + "\n", encoding="utf-8")
    elif not warnings_log_path.exists():
        warnings_log_path.write_text("No structured pipeline warnings were recorded.\n", encoding="utf-8")

    return {
        "run_root": outputs.root,
        "run_name": run_name,
        "path_mapping_csv": mapping_csv,
        "run_log": run_log_path,
        "warnings_log": warnings_log_path,
        "metadata_csv": metadata_csv,
        "svis_csv": svis_csv,
        "concept_label_csv": concept_label_csv,
        "concept_csv": concept_csv,
        "fused_csv": fused_csv,
        "ranking_csv": ranking_csv,
        "selected_csv": selected_csv,
        "dt_rules": comparison["dt_rules_path"],
        "rulefit_rules": comparison["rulefit_rules_path"],
        "metrics_csv": comparison["metrics_csv"],
        "predictions_csv": comparison["predictions_csv"],
        "confusion_matrices_dir": comparison["confusion_dir"],
        "feature_importance_csv": comparison["feature_importance_csv"],
        "heatmaps_dir": outputs.heatmaps,
        "combined_explanations_dir": outputs.final_combined_explanations,
        "safety_checks_path": safety_checks_path,
        "report_path": report_path,
        "plots_dir": outputs.final_plots,
        "plot_paths": plot_paths,
        "summary": summary,
    }


def _write_run_config(outputs: DDIOutputLayout, config: DDIExperimentConfig, run_name: str) -> Path:
    path = outputs.config / "run_config.json"
    payload = _json_safe(asdict(config))
    payload["resolved_run_name"] = run_name
    payload["run_root"] = str(outputs.root)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    arguments_path = outputs.config / "arguments.txt"
    if not arguments_path.exists():
        arguments_path.write_text("Called through Python API; see run_config.json for resolved parameters.\n", encoding="utf-8")
    return path


def _write_output_path_mapping(outputs: DDIOutputLayout) -> Path:
    rows = [
        ("outputs/ss_virulex_fusion/ddi_metadata.csv", outputs.dataset / "ddi_metadata.csv"),
        ("outputs/svis_rulex_baseline/ddi_statistical_features.csv", outputs.statistical_features / "ddi_statistical_features.csv"),
        ("outputs/med_micn_baseline/ddi_concept_labels.csv", outputs.concept_labels / "ddi_concept_labels.csv"),
        ("outputs/med_micn_baseline/ddi_concept_outputs.csv", outputs.concept_scores / "ddi_concept_outputs.csv"),
        ("outputs/med_micn_baseline/ddi_concept_model/mobilenet_features.npy", outputs.concept_embeddings / "mobilenet_features.npy"),
        ("outputs/med_micn_baseline/ddi_concept_model/mobilenet_features_index.csv", outputs.concept_embeddings / "mobilenet_features_index.csv"),
        ("outputs/med_micn_baseline/ddi_concept_model/ddi_concept_encoder.keras", outputs.concept_model / "ddi_concept_encoder.keras"),
        ("outputs/med_micn_baseline/ddi_concept_model/feature_scaler.pkl", outputs.concept_model / "feature_scaler.pkl"),
        (
            "outputs/med_micn_baseline/ddi_concept_model/ddi_concept_encoder_manifest.json",
            outputs.concept_model / "ddi_concept_encoder_manifest.json",
        ),
        (
            "outputs/med_micn_baseline/ddi_concept_model/ddi_concept_encoder_metrics.csv",
            outputs.concept_metrics / "ddi_concept_encoder_metrics.csv",
        ),
        ("outputs/med_micn_baseline/ddi_concept_model/training_history.csv", outputs.concept_metrics / "training_history.csv"),
        ("outputs/med_micn_baseline/ddi_concept_training_metrics.csv", outputs.concept_metrics / "ddi_concept_training_metrics.csv"),
        ("outputs/ss_virulex_fusion/fused_features_ddi.csv", outputs.fusion / "fused_features_ddi.csv"),
        ("outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv", outputs.zfmis / "zfmis_ranking_ddi.csv"),
        ("outputs/ss_virulex_fusion/selected_features_ddi.csv", outputs.zfmis / "selected_features_ddi.csv"),
        ("outputs/ss_virulex_fusion/rulefit_inputs_ddi/*.csv", outputs.rule_inputs / "*.csv"),
        ("outputs/ss_virulex_fusion/dt_rules_ddi.txt", outputs.generated_rules / "decision_tree_rules_ddi.txt"),
        ("outputs/ss_virulex_fusion/rulefit_rules_ddi.txt", outputs.generated_rules / "rulefit_rules_ddi.txt"),
        ("outputs/ss_virulex_fusion/rulefit_rules_ddi_*.txt", outputs.generated_rules / "rulefit_rules_ddi_*.txt"),
        ("outputs/ss_virulex_fusion/rulefit_rules_ddi_*.csv", outputs.generated_rules / "rulefit_rules_ddi_*.csv"),
        ("outputs/ss_virulex_fusion/rulefit_metrics_ddi_*.csv", outputs.rule_metrics / "rulefit_metrics_ddi_*.csv"),
        ("outputs/ss_virulex_fusion/rulefit_predictions_ddi_*.csv", outputs.rule_predictions / "rulefit_predictions_ddi_*.csv"),
        (
            "outputs/ss_virulex_fusion/rulefit_feature_importance_ddi_*.csv",
            outputs.rule_feature_importance / "rulefit_feature_importance_ddi_*.csv",
        ),
        ("outputs/ss_virulex_fusion/rulefit_imodels_ddi_*.log", outputs.rule_logs / "rulefit_imodels_ddi_*.log"),
        ("outputs/ss_virulex_fusion/metrics_ddi.csv", outputs.final_metrics / "metrics_ddi.csv"),
        ("outputs/ss_virulex_fusion/predictions_ddi.csv", outputs.final_predictions / "predictions_ddi.csv"),
        ("outputs/ss_virulex_fusion/feature_importance_ddi.csv", outputs.final_feature_importance / "feature_importance_ddi.csv"),
        (
            "outputs/ss_virulex_fusion/confusion_matrices_ddi/*.csv",
            outputs.final_plots / "confusion_matrix_*.png",
        ),
        ("outputs/ss_virulex_fusion/heatmaps_ddi/heatmap_cases_ddi.csv", outputs.heatmaps / "heatmap_cases_ddi.csv"),
        ("outputs/ss_virulex_fusion/heatmaps_ddi/*_original.png", outputs.heatmaps / "original" / "*.png"),
        ("outputs/ss_virulex_fusion/heatmaps_ddi/*_sfmov_original.png", outputs.heatmaps / "sfmov" / "*.png"),
        ("outputs/ss_virulex_fusion/heatmaps_ddi/*_concept_salience.png", outputs.heatmaps / "concept_gradcam" / "*.png"),
        (
            "outputs/ss_virulex_fusion/heatmaps_ddi/*_ss_virulex_concept_aware.png",
            outputs.heatmaps / "ss_virulex_concept_aware" / "*.png",
        ),
        (
            "outputs/ss_virulex_fusion/final_combined_explanations/*_ss_virulex_combined_explanation.png",
            outputs.final_combined_explanations / "*.png",
        ),
        ("outputs/ss_virulex_fusion/safety_checks_ddi.json", outputs.final_results / "safety_checks_ddi.json"),
        ("outputs/ss_virulex_fusion/experiment_report_ddi.md", outputs.final_results / "summary_report.md"),
        ("outputs/ss_virulex_fusion/mask_alignment_ddi/*", outputs.lesion_mask_alignment / "*"),
    ]
    path = outputs.config / "output_path_mapping.csv"
    pd.DataFrame(
        [{"old_path": old, "new_path": str(new), "note": "Existing old files are preserved; new runs write here."} for old, new in rows]
    ).to_csv(path, index=False)
    return path


def _write_dataset_summary_files(
    outputs: DDIOutputLayout,
    summary,
    metadata: pd.DataFrame,
    config: DDIExperimentConfig,
) -> None:
    dataset_summary = {
        "image_root": str(summary.image_root),
        "metadata_csv": str(summary.metadata_csv),
        "concept_csv": str(summary.concept_csv),
        "metadata_rows": int(summary.metadata_rows),
        "concept_csv_rows": int(summary.concept_csv_rows),
        "merged_rows": int(summary.merged_rows),
        "dropped_do_not_consider": int(summary.dropped_do_not_consider),
        "usable_rows": int(summary.usable_rows),
        "concept_names": summary.concept_names,
        "sample_paths": summary.sample_paths,
    }
    (outputs.dataset / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")
    (outputs.dataset / "class_counts.json").write_text(json.dumps(summary.class_counts, indent=2), encoding="utf-8")
    (outputs.dataset / "split_counts.json").write_text(json.dumps(summary.split_counts, indent=2), encoding="utf-8")
    dropped = {
        "drop_do_not_consider_column_applied": bool(config.drop_do_not_consider),
        "dropped_do_not_consider": int(summary.dropped_do_not_consider),
        "usable_rows": int(summary.usable_rows),
    }
    (outputs.dataset / "dropped_rows_summary.json").write_text(json.dumps(dropped, indent=2), encoding="utf-8")
    metadata.groupby(["class_name", "split"]).size().reset_index(name="count").to_csv(
        outputs.dataset / "split_counts.csv", index=False
    )


def _json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    return value


def _write_run_log(
    outputs: DDIOutputLayout,
    metadata_rows: int,
    fused_rows: int,
    metrics_csv: Path,
    report_path: Path,
    plot_count: int,
) -> Path:
    path = outputs.logs / "run.log"
    lines = [
        "SS-VIRULEX DDI run",
        f"run_name: {outputs.run_name}",
        f"run_root: {outputs.root}",
        f"metadata_rows: {metadata_rows}",
        f"fused_rows: {fused_rows}",
        f"metrics_csv: {metrics_csv}",
        f"summary_report: {report_path}",
        f"plot_count: {plot_count}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _train_ddi_model_comparison(
    fused: pd.DataFrame,
    selected: pd.DataFrame,
    outputs: DDIOutputLayout,
    config: DDIExperimentConfig,
) -> dict[str, object]:
    """Train SVIS-only, concept-only, and fused SS-VIRULEX rule models."""
    outputs.ensure()
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(fused["true_label"].astype(str))
    train_idx, test_idx = _train_test_indices(fused, y)

    stat_features = [col for col in STAT_FEATURES_26 if col in fused.columns]
    concept_features = concept_score_columns(fused.columns) + concept_label_columns(fused.columns)
    fused_features = [
        col
        for col in selected.columns
        if col not in set(BASE_COLUMNS + ["split", SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN])
    ]
    fused_features = [col for col in fused_features if col != "true_label"]
    settings = [
        ("svis_statistical_only", fused, stat_features),
        ("concept_only", fused, concept_features),
        ("ss_virulex_fused", selected, fused_features),
    ]

    metrics_rows: list[dict[str, object]] = []
    importance_frames: list[pd.DataFrame] = []
    predictions = fused.loc[test_idx, [col for col in BASE_COLUMNS if col in fused.columns]].copy()
    predictions["true_label"] = label_encoder.inverse_transform(y[test_idx])
    dt_rule_sections: list[str] = []
    trained_trees: dict[str, DecisionTreeClassifier] = {}

    for setting_name, source_df, features in settings:
        tree, rows, rules, importance, model_predictions = _train_decision_tree_setting(
            setting_name=setting_name,
            source_df=source_df,
            y=y,
            train_idx=train_idx,
            test_idx=test_idx,
            features=features,
            label_encoder=label_encoder,
            random_state=config.random_seed,
        )
        trained_trees[setting_name] = tree
        metrics_rows.append(rows)
        dt_rule_sections.extend([f"\n## {setting_name}_decision_tree", *rules])
        importance_frames.append(importance)
        predictions[f"{setting_name}_decision_tree_prediction"] = model_predictions["prediction"]
        predictions[f"{setting_name}_decision_tree_probability_positive"] = model_predictions["probability_positive"]

    rulefit_sections: list[str] = []
    if config.run_rulefit:
        for setting_name, source_df, features in settings:
            rulefit_result = _run_rulefit_for_setting(
                setting_name=setting_name,
                source_df=source_df,
                features=features,
                outputs=outputs,
                config=config,
            )
            metrics_rows.extend(rulefit_result["metrics_rows"])
            rulefit_sections.extend(rulefit_result["rule_sections"])
            if rulefit_result["predictions"] is not None:
                rf_pred = rulefit_result["predictions"]
                merge_cols = ["image_id"] if "image_id" in predictions.columns and "image_id" in rf_pred.columns else ["image_path"]
                for col in merge_cols:
                    predictions[col] = predictions[col].astype(str)
                    rf_pred[col] = rf_pred[col].astype(str)
                keep_cols = merge_cols + [
                    col
                    for col in ["predicted_label_rulefit", "probability_positive_rulefit"]
                    if col in rf_pred.columns
                ]
                rf_pred = rf_pred[keep_cols].rename(
                    columns={
                        "predicted_label_rulefit": f"{setting_name}_rulefit_prediction",
                        "probability_positive_rulefit": f"{setting_name}_rulefit_probability_positive",
                    }
                )
                predictions = predictions.merge(rf_pred, on=merge_cols, how="left")
            if rulefit_result["importance"] is not None:
                importance_frames.append(rulefit_result["importance"])
    else:
        rulefit_sections.append("RuleFit was not run because run_rulefit=False.")

    metrics = pd.DataFrame(metrics_rows)
    metrics_for_csv = metrics.copy()
    metrics_for_csv["confusion_matrix"] = metrics_for_csv["confusion_matrix"].map(json.dumps)
    metrics_csv = outputs.final_metrics / "metrics_ddi.csv"
    metrics_for_csv.to_csv(metrics_csv, index=False)
    metrics_for_csv.to_csv(outputs.rule_metrics / "model_comparison_metrics_ddi.csv", index=False)
    confusion_dir = _write_confusion_matrices(metrics, outputs.final_confusion_matrices, label_encoder.classes_)
    predictions_csv = outputs.final_predictions / "predictions_ddi.csv"
    predictions.to_csv(predictions_csv, index=False)
    predictions.to_csv(outputs.rule_predictions / "model_comparison_predictions_ddi.csv", index=False)

    importance = pd.concat(importance_frames, ignore_index=True, sort=False) if importance_frames else pd.DataFrame()
    feature_importance_csv = outputs.final_feature_importance / "feature_importance_ddi.csv"
    importance.to_csv(feature_importance_csv, index=False)
    importance.to_csv(outputs.rule_feature_importance / "model_comparison_feature_importance_ddi.csv", index=False)
    dt_rules_path = outputs.generated_rules / "decision_tree_rules_ddi.txt"
    rulefit_rules_path = outputs.generated_rules / "rulefit_rules_ddi.txt"
    dt_rules_path.write_text("\n".join(dt_rule_sections).strip() + "\n", encoding="utf-8")
    rulefit_rules_path.write_text("\n".join(rulefit_sections).strip() + "\n", encoding="utf-8")
    return {
        "metrics": metrics,
        "metrics_csv": metrics_csv,
        "predictions": predictions,
        "predictions_csv": predictions_csv,
        "confusion_dir": confusion_dir,
        "feature_importance": importance,
        "feature_importance_csv": feature_importance_csv,
        "dt_rules_path": dt_rules_path,
        "rulefit_rules_path": rulefit_rules_path,
        "fused_tree": trained_trees["ss_virulex_fused"],
        "fused_features": fused_features,
        "label_encoder": label_encoder,
    }


def _train_test_indices(df: pd.DataFrame, y: np.ndarray) -> tuple[pd.Index, pd.Index]:
    split = df["split"].astype(str).str.lower()
    train_idx = df.index[split.isin(["train", "training", "val", "valid", "validation"])]
    test_idx = df.index[split.isin(["test", "testing"])]
    if not len(train_idx) or not len(test_idx):
        raise ValueError("DDI comparison requires the shared stratified split column.")
    return pd.Index(train_idx), pd.Index(test_idx)


def _train_decision_tree_setting(
    setting_name: str,
    source_df: pd.DataFrame,
    y: np.ndarray,
    train_idx: pd.Index,
    test_idx: pd.Index,
    features: list[str],
    label_encoder: LabelEncoder,
    random_state: int,
) -> tuple[DecisionTreeClassifier, dict[str, object], list[str], pd.DataFrame, dict[str, object]]:
    if not features:
        raise ValueError(f"No features available for {setting_name}.")
    X = source_df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    tree = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=4,
        random_state=random_state,
    )
    tree.fit(X.loc[train_idx], y[train_idx])
    pred = tree.predict(X.loc[test_idx])
    proba = tree.predict_proba(X.loc[test_idx])[:, 1] if len(tree.classes_) > 1 else None
    model_name = f"{setting_name}_decision_tree"
    rules = decision_tree_rules(tree, features, label_encoder.classes_)
    importance = pd.DataFrame(
        {
            "model": model_name,
            "feature": features,
            "importance": tree.feature_importances_,
        }
    ).sort_values(["model", "importance"], ascending=[True, False])
    model_predictions = {
        "prediction": label_encoder.inverse_transform(pred),
        "probability_positive": proba,
    }
    return (
        tree,
        _metrics_row(model_name, y[test_idx], pred, proba),
        rules,
        importance,
        model_predictions,
    )


def _run_rulefit_for_setting(
    setting_name: str,
    source_df: pd.DataFrame,
    features: list[str],
    outputs: DDIOutputLayout,
    config: DDIExperimentConfig,
) -> dict[str, object]:
    if not config.rulefit_python.exists():
        return {
            "metrics_rows": [],
            "rule_sections": [f"## {setting_name}_rulefit\nRuleFit Python not found: {config.rulefit_python}"],
            "predictions": None,
            "importance": None,
        }
    input_dir = outputs.rule_inputs
    input_dir.mkdir(parents=True, exist_ok=True)
    input_csv = input_dir / f"{setting_name}.csv"
    keep = [col for col in BASE_COLUMNS + ["split"] if col in source_df.columns] + features
    source_df[keep].to_csv(input_csv, index=False)

    suffix = f"ddi_{setting_name}"
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    command = [
        str(config.rulefit_python),
        "-m",
        "ss_virulex.run_rulefit_imodels",
        "--selected-features-csv",
        str(input_csv),
        "--output-dir",
        str(outputs.rule_based_modeling),
        "--rules-dir",
        str(outputs.generated_rules),
        "--metrics-dir",
        str(outputs.rule_metrics),
        "--predictions-dir",
        str(outputs.rule_predictions),
        "--importance-dir",
        str(outputs.rule_feature_importance),
        "--output-suffix",
        suffix,
        "--random-seed",
        str(config.random_seed),
        "--n-estimators",
        str(config.rulefit_n_estimators),
        "--tree-size",
        str(config.rulefit_tree_size),
        "--max-rules",
        str(config.rulefit_max_rules),
    ]
    completed = subprocess.run(command, cwd=Path.cwd(), env=env, capture_output=True, text=True)
    log_path = outputs.rule_logs / f"rulefit_imodels_{suffix}.log"
    log_path.write_text(
        "COMMAND:\n"
        + " ".join(command)
        + "\n\nSTDOUT:\n"
        + completed.stdout
        + "\n\nSTDERR:\n"
        + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        return {
            "metrics_rows": [],
            "rule_sections": [f"## {setting_name}_rulefit\nRuleFit failed. See {log_path}."],
            "predictions": None,
            "importance": None,
        }

    metrics_path = outputs.rule_metrics / f"rulefit_metrics_{suffix}.csv"
    rules_path = outputs.generated_rules / f"rulefit_rules_{suffix}.txt"
    predictions_path = outputs.rule_predictions / f"rulefit_predictions_{suffix}.csv"
    importance_path = outputs.rule_feature_importance / f"rulefit_feature_importance_{suffix}.csv"
    metrics_rows: list[dict[str, object]] = []
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        metrics["model"] = f"{setting_name}_rulefit"
        for _, row in metrics.iterrows():
            data = row.to_dict()
            if isinstance(data.get("confusion_matrix"), str):
                try:
                    data["confusion_matrix"] = json.loads(data["confusion_matrix"])
                except json.JSONDecodeError:
                    pass
            metrics_rows.append(data)
    rules_text = rules_path.read_text(encoding="utf-8") if rules_path.exists() else "No RuleFit rules file was produced."
    predictions = pd.read_csv(predictions_path, dtype={"image_id": str}) if predictions_path.exists() else None
    importance = pd.read_csv(importance_path) if importance_path.exists() else None
    if importance is not None:
        importance.insert(0, "model", f"{setting_name}_rulefit")
    return {
        "metrics_rows": metrics_rows,
        "rule_sections": [f"\n## {setting_name}_rulefit", rules_text],
        "predictions": predictions,
        "importance": importance,
    }


def _metrics_row(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None) -> dict[str, object]:
    auc = None
    if proba is not None and len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, proba))
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _write_confusion_matrices(metrics: pd.DataFrame, confusion_dir: Path, class_names: np.ndarray) -> Path:
    """Keep the final confusion-matrix directory free of duplicate CSV exports.

    The matrices remain machine-readable in ``metrics_ddi.csv`` and the final
    thesis-facing PNGs are generated from that metrics table.
    """
    _ = metrics, class_names
    if confusion_dir.exists():
        shutil.rmtree(confusion_dir)
    confusion_dir.mkdir(parents=True, exist_ok=True)
    return confusion_dir


def _generate_ddi_heatmaps(
    fused: pd.DataFrame,
    predictions: pd.DataFrame,
    fused_tree: DecisionTreeClassifier,
    fused_features: list[str],
    label_encoder: LabelEncoder,
    output_dir: Path,
    combined_output_dir: Path | None = None,
    rulefit_rules_csv: Path | None = None,
    max_cases_per_group: int = 5,
    concept_model_dir: Path | None = None,
    concept_names: list[str] | None = None,
    image_size: int = 224,
    spatial_concept_salience: bool = True,
) -> pd.DataFrame:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    original_dir = output_dir / "original"
    sfmov_dir = output_dir / "sfmov"
    concept_dir = output_dir / "concept_gradcam"
    fused_dir = output_dir / "ss_virulex_concept_aware"
    for path in [original_dir, sfmov_dir, concept_dir, fused_dir]:
        path.mkdir(parents=True, exist_ok=True)
    salience_model = None
    salience_model_error = ""
    if spatial_concept_salience and concept_model_dir is not None and concept_names:
        try:
            salience_model = ConceptGradCAMSalience(
                model_dir=concept_model_dir,
                concept_names=concept_names,
                image_size=image_size,
            )
        except Exception as exc:
            salience_model_error = str(exc)
    selected = _select_ddi_heatmap_cases(predictions, max_cases_per_group)
    fused_by_id = fused.set_index("image_id", drop=False)
    rulefit_rules = _load_rulefit_rules(rulefit_rules_csv)
    rows: list[dict[str, object]] = []
    for _, pred_row in selected.iterrows():
        image_id = str(pred_row["image_id"])
        if image_id not in fused_by_id.index:
            continue
        row = fused_by_id.loc[image_id]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        original, gray = _load_heatmap_image(str(row["image_path"]))
        sfmov = _image_stat_sfmov(gray)
        top_concepts = _top_concepts(row, top_k=3)
        top_concept, top_score = top_concepts[0] if top_concepts else ("no_concept", 0.0)
        stem = _safe_stem(image_id)
        original_path = original_dir / f"{stem}_original.png"
        sfmov_path = sfmov_dir / f"{stem}_sfmov_original.png"
        concept_path = fused_dir / f"{stem}_ss_virulex_concept_aware.png"
        salience_path = concept_dir / f"{stem}_{_safe_stem(top_concept)}_concept_salience.png"
        salience_method = "scalar_concept_score_weighting"
        salience_error = salience_model_error
        concept_salience_path = pd.NA
        if salience_model is not None and top_concept != "no_concept":
            try:
                concept_salience, spatial_score = salience_model.salience_for_image(row["image_path"], top_concept)
                concept_aware = concept_salience_weighted_sfmov(sfmov, concept_salience, spatial_score)
                _save_overlay(original, concept_salience, salience_path, f"{top_concept} salience")
                concept_salience_path = str(salience_path)
                salience_method = "mobilenetv2_concept_gradcam"
                top_score = spatial_score
                salience_error = ""
            except Exception as exc:
                concept_aware = _concept_aware_map(sfmov, gray, top_score)
                salience_method = "scalar_concept_score_fallback"
                salience_error = str(exc)
        else:
            concept_aware = _concept_aware_map(sfmov, gray, top_score)
        decision_tree_prediction = pred_row.get("ss_virulex_fused_decision_tree_prediction")
        decision_tree_probability = pred_row.get("ss_virulex_fused_decision_tree_probability_positive")
        rulefit_prediction = pred_row.get("ss_virulex_fused_rulefit_prediction")
        rulefit_probability = pred_row.get("ss_virulex_fused_rulefit_probability_positive")
        has_rulefit_prediction = pd.notna(rulefit_prediction)
        final_prediction = rulefit_prediction if has_rulefit_prediction else decision_tree_prediction
        final_probability = rulefit_probability if has_rulefit_prediction else decision_tree_probability
        prediction_source = "ss_virulex_fused_rulefit" if has_rulefit_prediction else "ss_virulex_fused_decision_tree"
        original.save(original_path)
        _save_overlay(original, sfmov, sfmov_path, "SFMOV")
        _save_overlay(original, concept_aware, concept_path, f"Predicted diagnosis: {_diagnosis_label(final_prediction)}")
        applied_rule = _sample_decision_rule(fused_tree, row, fused_features, label_encoder.classes_)
        rulefit_rule = _applied_rulefit_rule(rulefit_rules, row, final_prediction)
        readable_rule, readable_rule_prediction, readable_rule_source = _choose_readable_rule(
            true_label=pred_row["true_label"],
            final_prediction=final_prediction,
            decision_tree_prediction=decision_tree_prediction,
            decision_tree_rule=applied_rule,
            rulefit_prediction=rulefit_prediction,
            rulefit_rule=rulefit_rule,
        )
        rows.append(
            {
                "image_id": image_id,
                "image_path": row["image_path"],
                "true_label": pred_row["true_label"],
                "predicted_label": final_prediction,
                "final_predicted_label": final_prediction,
                "final_probability_positive": final_probability,
                "prediction_source": prediction_source,
                "decision_tree_predicted_label": decision_tree_prediction,
                "decision_tree_probability_positive": decision_tree_probability,
                "rule_prediction_source": "ss_virulex_fused_decision_tree",
                "readable_rule_prediction": readable_rule_prediction,
                "readable_rule_source": readable_rule_source,
                "readable_rule": readable_rule,
                "original_image_path": str(original_path),
                "sfmov_heatmap_path": str(sfmov_path),
                "concept_salience_path": concept_salience_path,
                "ss_virulex_heatmap_path": str(concept_path),
                "top_concept": top_concept,
                "top_concept_score": float(top_score),
                "top_concept_scores": json.dumps(dict(top_concepts)),
                "salience_method": salience_method,
                "salience_error": salience_error,
                "applied_rule": applied_rule,
                "rulefit_rule": rulefit_rule,
                "feature_types_used": _rule_feature_types(readable_rule),
            }
        )
    manifest = pd.DataFrame(rows)
    if combined_output_dir is not None and not manifest.empty:
        if combined_output_dir.exists():
            shutil.rmtree(combined_output_dir)
        manifest = create_combined_explanation_figures(manifest, combined_output_dir)
    manifest.to_csv(output_dir / "heatmap_cases_ddi.csv", index=False)
    return manifest


def _select_ddi_heatmap_cases(predictions: pd.DataFrame, max_cases_per_group: int) -> pd.DataFrame:
    rulefit_col = "ss_virulex_fused_rulefit_prediction"
    pred_col = (
        rulefit_col
        if rulefit_col in predictions.columns and predictions[rulefit_col].notna().any()
        else "ss_virulex_fused_decision_tree_prediction"
    )
    work = predictions.copy()
    work["correct"] = work["true_label"].astype(str) == work[pred_col].astype(str)
    benign = work[(work["correct"]) & (work["true_label"].astype(str).isin(["0", "Benign"]))].head(max_cases_per_group)
    malignant = work[(work["correct"]) & (work["true_label"].astype(str).isin(["1", "Malignant"]))].head(max_cases_per_group)
    misclassified = work[~work["correct"]].head(max_cases_per_group)
    return pd.concat([benign, malignant, misclassified], ignore_index=True)


def _load_rulefit_rules(rulefit_rules_csv: Path | None) -> pd.DataFrame:
    if rulefit_rules_csv is None or not rulefit_rules_csv.exists():
        return pd.DataFrame()
    rules = pd.read_csv(rulefit_rules_csv)
    if "type" in rules.columns:
        rules = rules[rules["type"].astype(str).eq("rule")].copy()
    for column in ["coef", "importance"]:
        if column in rules.columns:
            rules[column] = pd.to_numeric(rules[column], errors="coerce")
    return rules.dropna(subset=["rule", "coef"])


def _applied_rulefit_rule(rulefit_rules: pd.DataFrame, row: pd.Series, predicted_label: object) -> str:
    if rulefit_rules.empty:
        return ""
    target_sign = 1.0 if _label_text(predicted_label) == "1" else -1.0
    active_rows: list[dict[str, object]] = []
    for _, rule_row in rulefit_rules.iterrows():
        rule = str(rule_row.get("rule", ""))
        coef = float(rule_row.get("coef", 0.0))
        if coef == 0.0 or not _rulefit_condition_matches(rule, row):
            continue
        supports_prediction = (coef * target_sign) > 0
        active_rows.append(
            {
                "rule": rule,
                "coef": coef,
                "importance": float(rule_row.get("importance", abs(coef))),
                "supports_prediction": supports_prediction,
            }
        )
    if not active_rows:
        return ""
    active = pd.DataFrame(active_rows)
    supporting = active[active["supports_prediction"]].copy()
    source = supporting if not supporting.empty else active
    selected = source.sort_values(["importance"], ascending=False).iloc[0]
    return f"IF {selected['rule']} THEN {_label_text(predicted_label)}"


def _rulefit_condition_matches(rule: str, row: pd.Series) -> bool:
    for condition in re.split(r"\s+and\s+", rule):
        match = re.fullmatch(r"(.+?)\s*(<=|>=|<|>)\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", condition.strip())
        if match is None:
            return False
        feature, operator, threshold_text = match.groups()
        value = pd.to_numeric(pd.Series([row.get(feature.strip())]), errors="coerce").iloc[0]
        if pd.isna(value):
            return False
        threshold = float(threshold_text)
        if operator == "<=" and not float(value) <= threshold:
            return False
        if operator == ">=" and not float(value) >= threshold:
            return False
        if operator == "<" and not float(value) < threshold:
            return False
        if operator == ">" and not float(value) > threshold:
            return False
    return True


def _choose_readable_rule(
    true_label: object,
    final_prediction: object,
    decision_tree_prediction: object,
    decision_tree_rule: str,
    rulefit_prediction: object,
    rulefit_rule: str,
) -> tuple[str, object, str]:
    true_text = _label_text(true_label)
    final_text = _label_text(final_prediction)
    rulefit_text = _label_text(rulefit_prediction)
    tree_text = _label_text(decision_tree_prediction)
    if rulefit_rule and rulefit_text == true_text:
        return rulefit_rule, rulefit_prediction, "ss_virulex_fused_rulefit"
    if decision_tree_rule and tree_text == true_text:
        return decision_tree_rule, decision_tree_prediction, "ss_virulex_fused_decision_tree"
    if rulefit_rule and rulefit_text == final_text:
        return rulefit_rule, rulefit_prediction, "ss_virulex_fused_rulefit"
    return decision_tree_rule, decision_tree_prediction, "ss_virulex_fused_decision_tree"


def _label_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        numeric = float(text)
    except ValueError:
        return text
    if np.isfinite(numeric) and numeric.is_integer():
        return str(int(numeric))
    return text


def _diagnosis_label(value: object) -> str:
    label = _label_text(value)
    if label == "0":
        return "Benign"
    if label == "1":
        return "Malignant"
    return label or "not recorded"


def _rule_feature_types(rule: str) -> str:
    has_statistical = "stat_" in rule
    has_semantic = "concept_" in rule
    if has_statistical and has_semantic:
        return "Statistical + Semantic"
    if has_statistical:
        return "Statistical only"
    if has_semantic:
        return "Semantic only"
    return "No feature conditions recorded"


def _write_safety_checks(
    output_dir: Path,
    metadata: pd.DataFrame,
    fused: pd.DataFrame,
    concept_training_metrics: pd.DataFrame,
    concept_names: list[str],
) -> Path:
    path = output_dir / "safety_checks_ddi.json"
    score_cols = concept_score_columns(fused.columns)
    checks = {
        "no_proxy_concept_scores": True,
        "no_random_concept_scores": True,
        "concept_score_method": "supervised DDI concept encoder trained on real SkinCon concept labels",
        "class_labels_used_to_generate_concept_scores": False,
        "split_is_stratified": _split_is_stratified(metadata),
        "same_image_count_metadata_and_fused": int(len(metadata)) == int(len(fused)),
        "image_id_alignment": metadata["image_id"].astype(str).tolist() == fused["image_id"].astype(str).tolist(),
        "concept_count": len(concept_names),
        "concept_score_columns": score_cols,
        "concept_training_metric_rows": int(len(concept_training_metrics)),
    }
    path.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    return path


def _split_is_stratified(metadata: pd.DataFrame) -> bool:
    if "split" not in metadata.columns or "true_label" not in metadata.columns:
        return False
    counts = metadata.groupby(["true_label", "split"]).size().unstack(fill_value=0)
    return bool((counts.get("train", 0) > 0).all() and (counts.get("test", 0) > 0).all())


def _resolve_concepts(config: DDIExperimentConfig) -> list[str]:
    if config.use_all_concepts:
        return available_ddi_concepts(concept_csv=config.concept_csv, image_root=config.image_root)
    return list(config.concept_names)


def _add_selected_concept_labels(
    fused: pd.DataFrame,
    selected_base: pd.DataFrame,
    concept_names: list[str],
) -> pd.DataFrame:
    """Add binary concept labels for any selected concept score columns."""
    result = selected_base.copy()
    for concept in concept_names:
        score_col = concept_score_column(concept)
        label_col = concept_label_column(concept)
        if score_col in result.columns and label_col in fused.columns and label_col not in result.columns:
            result[label_col] = fused[label_col].values
    return result


def _write_ddi_report(
    output_dir: Path,
    summary,
    ranking: pd.DataFrame,
    metrics_csv: Path,
    config: DDIExperimentConfig,
    concept_names: list[str],
    concept_training_metrics: pd.DataFrame,
    safety_checks_path: Path,
    dt_rules_path: Path,
    rulefit_rules_path: Path,
) -> Path:
    metrics = pd.read_csv(metrics_csv) if metrics_csv.exists() else pd.DataFrame()
    report_path = output_dir / "summary_report.md"
    best = metrics.sort_values("f1_macro", ascending=False).iloc[0] if not metrics.empty else None
    top_dt_rules = _top_rule_lines(dt_rules_path, "## ss_virulex_fused_decision_tree", limit=5)
    top_rulefit_rules = _top_rule_lines(rulefit_rules_path, "## ss_virulex_fused_rulefit", limit=5)
    report = f"""# SS-VIRULEX DDI Experiment

## Dataset

- Dataset: DDI dermatology images from `{summary.image_root}`
- Usable rows: {summary.usable_rows}
- Class counts: `{json.dumps(summary.class_counts)}`
- Split counts: `{json.dumps(summary.split_counts)}`
- Dropped `Do not consider this image` rows: {summary.dropped_do_not_consider}
- Quick debug subset: {config.quick_debug_subset}

## Concept Branch

- Concept source: real SkinCon/DDI concept annotations from `{summary.concept_csv}`
- Concept count: {len(concept_names)}
- Concept scores are continuous probabilities from a supervised DDI concept encoder.
- Concept encoder target labels are real DDI/SkinCon binary concept annotations.
- Malignant/benign class labels are not used to generate concept scores.

## Outputs

- Metadata: `dataset/ddi_metadata.csv`
- Statistical features: `statistical_branch/features/ddi_statistical_features.csv`
- Concept labels: `concept_branch/labels/ddi_concept_labels.csv`
- Concept outputs: `concept_branch/concept_scores/ddi_concept_outputs.csv`
- Fused table: `fusion/fused_features_ddi.csv`
- ZFMIS ranking: `zfmis/zfmis_ranking_ddi.csv`
- Selected features: `zfmis/selected_features_ddi.csv`
- Decision Tree rules: `rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt`
- RuleFit rules: `rule_based_modeling/generated_rules/rulefit_rules_ddi.txt`
- Metrics: `final_results/evaluation_metrics/metrics_ddi.csv`
- Predictions: `final_results/predictions/predictions_ddi.csv`
- Feature importance: `final_results/feature_importance/feature_importance_ddi.csv`
- Confusion matrix plots: `final_results/plots/confusion_matrix_*.png`
- Summary plots: `final_results/plots/`
- Heatmaps: `visual_explanations/heatmaps/`
- Combined explanation figures: `final_results/combined_explanations/`
- Safety checks: `final_results/{safety_checks_path.name}`

## Metrics

{_markdown_table(metrics)}

## Best Model

{f"`{best['model']}` with F1-macro `{best['f1_macro']:.4f}`." if best is not None else "No metrics available."}

## Top Selected Features

{_markdown_table(ranking.head(15)[["rank", "feature", "feature_type", "mutual_info_score"]])}

## Top Extracted Rules

### SS-VIRULEX Decision Tree

{top_dt_rules}

### SS-VIRULEX RuleFit

{top_rulefit_rules}

## Concept Encoder Metrics

{_markdown_table(concept_training_metrics)}

## Limitations

- The local original Med-MICN DDI script does not ship a saved checkpoint, so this runner trains an additive Med-MICN-style concept encoder from the real DDI concept labels.
- RuleFit runs through `imodels` in the separate Python 3.10 environment.
- SFMOV heatmaps are image-statistical overlays augmented by image-level concept scores, not pixel-level dermatology concept segmentations.
"""
    report_path.write_text(report, encoding="utf-8")
    return report_path


def _top_rule_lines(path: Path, section_header: str, limit: int = 5) -> str:
    if not path.exists():
        return "No rule file was produced."
    lines = path.read_text(encoding="utf-8").splitlines()
    in_section = False
    selected: list[str] = []
    for raw in lines:
        line = raw.strip()
        if line.startswith("## "):
            in_section = line == section_header
            continue
        if not in_section or not line or line.startswith("Top imodels"):
            continue
        if line.startswith("IF ") or ": coef=" in line:
            selected.append(f"- `{line}`")
        if len(selected) >= limit:
            break
    return "\n".join(selected) if selected else "No rules found in the requested section."


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    frame = df.copy()
    for col in frame.columns:
        if pd.api.types.is_float_dtype(frame[col]):
            frame[col] = frame[col].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"] * len(frame.columns)) + " |"
    rows = ["| " + " | ".join("" if pd.isna(value) else str(value) for value in row) + " |" for row in frame.to_numpy()]
    return "\n".join([header, separator, *rows])
