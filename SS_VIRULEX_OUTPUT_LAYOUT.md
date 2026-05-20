# SS-VIRULEX DDI Output Layout

New DDI runs are written as self-contained folders:

```text
outputs/
  ss_virulex_ddi/
    LATEST_RUN.txt
    <run_name>/
      config/
        run_config.json
        arguments.txt
        output_path_mapping.csv
      dataset/
        ddi_metadata.csv
        dataset_summary.json
        class_counts.json
        split_counts.json
        split_counts.csv
        dropped_rows_summary.json
      statistical_branch/
        features/
          ddi_statistical_features.csv
      concept_branch/
        labels/
          ddi_concept_labels.csv
        concept_scores/
          ddi_concept_outputs.csv
        embeddings/
          mobilenet_features.npy
          mobilenet_features_index.csv
        model/
          ddi_concept_encoder.keras
          feature_scaler.pkl
          ddi_concept_encoder_manifest.json
        metrics/
          ddi_concept_encoder_metrics.csv
          training_history.csv
          ddi_concept_training_metrics.csv
      fusion/
        fused_features_ddi.csv
      zfmis/
        zfmis_ranking_ddi.csv
        selected_features_base_ddi.csv
        selected_features_ddi.csv
      rule_based_modeling/
        inputs/
        generated_rules/
        metrics/
        predictions/
        feature_importance/
        logs/
      visual_explanations/
        heatmaps/
          heatmap_cases_ddi.csv
          original/
          sfmov/
          concept_gradcam/
          ss_virulex_concept_aware/
      lesion_mask_alignment/
        per_image_mask_alignment_ddi.csv
        summary_mask_alignment_ddi.csv
        threshold_mask_alignment_ddi.csv
        missing_masks_ddi.csv
        mask_alignment_errors_ddi.csv
        mask_alignment_manifest.json
        numeric_maps/
        overlays/
      final_results/
        predictions/
          predictions_ddi.csv
        evaluation_metrics/
          metrics_ddi.csv
        confusion_matrices/
        feature_importance/
          feature_importance_ddi.csv
        plots/
          metric_comparison_bar_chart.png
          confusion_matrix_heatmaps.png
          confusion_matrix_<model>.png
          feature_importance_top15.png
          zfmis_ranking_top20.png
          concept_encoder_performance.png
          plot_manifest.csv
        summary_report.md
        safety_checks_ddi.json
      logs/
        run.log
        warnings.log
```

## Main Command

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_experiment \
  --run-name ddi_main
```

If `--run-name` is omitted, the runner creates a timestamped name such as `ddi_20260513_153012`.

## Add-on Commands

Regenerate heatmaps for the latest structured run:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_spatial_heatmaps
```

Evaluate heatmap-to-lesion-mask alignment for the latest structured run:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_mask_alignment \
  --mask-root /actual/path/to/FEDD/ddi_labels
```

## Old to New Path Mapping

| Legacy path | New structured path |
|---|---|
| `outputs/ss_virulex_fusion/ddi_metadata.csv` | `outputs/ss_virulex_ddi/<run_name>/dataset/ddi_metadata.csv` |
| `outputs/svis_rulex_baseline/ddi_statistical_features.csv` | `outputs/ss_virulex_ddi/<run_name>/statistical_branch/features/ddi_statistical_features.csv` |
| `outputs/med_micn_baseline/ddi_concept_labels.csv` | `outputs/ss_virulex_ddi/<run_name>/concept_branch/labels/ddi_concept_labels.csv` |
| `outputs/med_micn_baseline/ddi_concept_outputs.csv` | `outputs/ss_virulex_ddi/<run_name>/concept_branch/concept_scores/ddi_concept_outputs.csv` |
| `outputs/med_micn_baseline/ddi_concept_model/` | `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/`, `embeddings/`, and `metrics/` |
| `outputs/ss_virulex_fusion/fused_features_ddi.csv` | `outputs/ss_virulex_ddi/<run_name>/fusion/fused_features_ddi.csv` |
| `outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv` | `outputs/ss_virulex_ddi/<run_name>/zfmis/zfmis_ranking_ddi.csv` |
| `outputs/ss_virulex_fusion/selected_features_ddi.csv` | `outputs/ss_virulex_ddi/<run_name>/zfmis/selected_features_ddi.csv` |
| `outputs/ss_virulex_fusion/rulefit_inputs_ddi/` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/inputs/` |
| `outputs/ss_virulex_fusion/dt_rules_ddi.txt` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt` |
| `outputs/ss_virulex_fusion/rulefit_rules_ddi.txt` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/generated_rules/rulefit_rules_ddi.txt` |
| `outputs/ss_virulex_fusion/rulefit_metrics_ddi_*.csv` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/metrics/rulefit_metrics_ddi_*.csv` |
| `outputs/ss_virulex_fusion/rulefit_predictions_ddi_*.csv` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/predictions/rulefit_predictions_ddi_*.csv` |
| `outputs/ss_virulex_fusion/rulefit_feature_importance_ddi_*.csv` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/feature_importance/rulefit_feature_importance_ddi_*.csv` |
| `outputs/ss_virulex_fusion/rulefit_imodels_ddi_*.log` | `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/logs/rulefit_imodels_ddi_*.log` |
| `outputs/ss_virulex_fusion/metrics_ddi.csv` | `outputs/ss_virulex_ddi/<run_name>/final_results/evaluation_metrics/metrics_ddi.csv` |
| `outputs/ss_virulex_fusion/predictions_ddi.csv` | `outputs/ss_virulex_ddi/<run_name>/final_results/predictions/predictions_ddi.csv` |
| `outputs/ss_virulex_fusion/feature_importance_ddi.csv` | `outputs/ss_virulex_ddi/<run_name>/final_results/feature_importance/feature_importance_ddi.csv` |
| `outputs/ss_virulex_fusion/confusion_matrices_ddi/` | `outputs/ss_virulex_ddi/<run_name>/final_results/confusion_matrices/` |
| `outputs/ss_virulex_fusion/heatmaps_ddi/` | `outputs/ss_virulex_ddi/<run_name>/visual_explanations/heatmaps/` |
| `outputs/ss_virulex_fusion/mask_alignment_ddi/` | `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/` |
| `outputs/ss_virulex_fusion/safety_checks_ddi.json` | `outputs/ss_virulex_ddi/<run_name>/final_results/safety_checks_ddi.json` |
| `outputs/ss_virulex_fusion/experiment_report_ddi.md` | `outputs/ss_virulex_ddi/<run_name>/final_results/summary_report.md` |

The same mapping is generated for each run in `config/output_path_mapping.csv`.
