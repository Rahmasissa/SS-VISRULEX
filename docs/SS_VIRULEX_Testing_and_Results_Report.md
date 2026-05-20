# SS-VIRULEX Testing and Results Report

Generated for the current repository state on 2026-05-14.

This report is based on the structured DDI run named `ddi_main` under:

`outputs/ss_virulex_ddi/ddi_main/`

No model training was rerun to prepare this report. The report was produced by inspecting the current codebase and saved experiment artifacts.

## 1. Purpose of This Report

This document summarizes the current experimental setup, testing methodology, generated outputs, and observed results of the implemented SS-VIRULEX pipeline. It is intended to support the writing of Chapter 4 of the bachelor thesis, "Testing and Results."

The report is deliberately codebase-grounded and output-grounded. It distinguishes between:

- results that are actually measured and saved in the current run,
- functionality that is implemented but not represented by saved evaluation outputs,
- useful future testing that has not yet been performed.

## 2. Codebase and Experiment Sources Reviewed

### Code Sources

| Source | Relevance |
| --- | --- |
| `ss_virulex/run_ddi_experiment.py` | Command-line entry point for the DDI experiment. It records the run name, full-dataset flag, RuleFit Python path, heatmap settings, and other execution arguments. |
| `ss_virulex/ddi_experiment.py` | Main DDI pipeline orchestration. It creates metadata, exports statistical features, exports and trains the concept branch, fuses features, runs ZFMIS, trains Decision Tree and RuleFit models, generates heatmaps, writes safety checks, writes the summary report, and calls summary plot generation. |
| `ss_virulex/ddi_dataset.py` | DDI metadata loading, DDI/SkinCon merge, removal of rows marked `Do not consider this image`, image-path validation, metadata output, and stratified train/test split creation. |
| `ss_virulex/svis_export.py` | SVIS-style statistical feature extraction from MobileNetV2 image features and export of the 26 statistical descriptors. |
| `ss_virulex/ddi_concept_training.py` | Supervised DDI concept encoder training from real DDI/SkinCon labels, MobileNetV2 feature extraction/cache, feature scaling, Keras concept head, concept score export, concept metrics, model checkpoint, scaler, and training history. |
| `ss_virulex/fusion.py` | Joining of statistical and concept branch outputs into one fused SS-VIRULEX feature table using `image_id`. |
| `ss_virulex/zfmis.py` | Augmented ZFMIS feature ranking and top-k feature selection over statistical features and concept-score features. |
| `ss_virulex/run_rulefit_imodels.py` | RuleFit implementation through `imodels.RuleFitClassifier` in the Python 3.10 RuleFit environment. |
| `ss_virulex/concept_salience.py` | Concept-specific Grad-CAM salience generation from the trained DDI concept encoder and fusion of salience with SFMOV maps. |
| `ss_virulex/ddi_mask_alignment.py` | Optional lesion-mask-alignment evaluation implementation. It computes attribution-to-lesion-mask metrics, but no saved alignment outputs were found for the current `ddi_main` run. |
| `ss_virulex/ddi_plots.py` | Summary plot generation for model metrics, confusion matrices, feature importance, ZFMIS ranking, and concept encoder performance. |
| `ss_virulex/config.py` | Structured output layout for DDI runs under `outputs/ss_virulex_ddi/<run_name>/`. |

### Saved Experiment Artifacts Reviewed

| Artifact | Relevance |
| --- | --- |
| `outputs/ss_virulex_ddi/ddi_main/config/run_config.json` | Resolved experiment configuration. Confirms `run_name=ddi_main`, `test_fraction=0.2`, `random_seed=42`, `top_k=12`, `concept_epochs=30`, `run_rulefit=true`, and `generate_heatmaps=true`. |
| `outputs/ss_virulex_ddi/ddi_main/config/arguments.txt` | Saved command: `python -m ss_virulex.run_ddi_experiment --run-name ddi_main --full-dataset --rulefit-python .venv310-rulefit/bin/python`. |
| `outputs/ss_virulex_ddi/ddi_main/logs/run.log` | Confirms run root, metadata rows, fused rows, metrics CSV path, and summary report path. |
| `outputs/ss_virulex_ddi/ddi_main/logs/warnings.log` | Contains `No structured pipeline warnings were recorded.` |
| `outputs/ss_virulex_ddi/ddi_main/final_results/summary_report.md` | Generated run report containing dataset statistics, output inventory, model metrics, selected features, sample rules, concept metrics, and limitations. |
| `outputs/ss_virulex_ddi/ddi_main/final_results/safety_checks_ddi.json` | Safety and integrity checks: no random/proxy concept scores, no class-label concept leakage, stratified split, matching metadata/fused counts, image ID alignment. |
| `outputs/ss_virulex_ddi/ddi_main/dataset/*.json` and `dataset/ddi_metadata.csv` | Dataset summary, class counts, split counts, dropped-row summary, and final metadata table. |
| `outputs/ss_virulex_ddi/ddi_main/statistical_branch/features/ddi_statistical_features.csv` | Statistical branch output, 433 rows and 33 columns. |
| `outputs/ss_virulex_ddi/ddi_main/concept_branch/labels/ddi_concept_labels.csv` | Exported DDI/SkinCon concept labels, 433 rows and 33 columns. |
| `outputs/ss_virulex_ddi/ddi_main/concept_branch/concept_scores/ddi_concept_outputs.csv` | Learned continuous concept scores and thresholded concept labels, 433 rows and 33 columns. |
| `outputs/ss_virulex_ddi/ddi_main/concept_branch/model/` | Saved Keras concept encoder, saved feature scaler, and model manifest. |
| `outputs/ss_virulex_ddi/ddi_main/concept_branch/metrics/` | Per-concept metrics and training history. |
| `outputs/ss_virulex_ddi/ddi_main/fusion/fused_features_ddi.csv` | Fused statistical-plus-concept feature table, 433 rows and 62 columns. |
| `outputs/ss_virulex_ddi/ddi_main/zfmis/` | ZFMIS ranking and selected feature table. |
| `outputs/ss_virulex_ddi/ddi_main/rule_based_modeling/` | RuleFit inputs, generated rules, per-setting RuleFit metrics, per-setting predictions, feature importance, and logs. |
| `outputs/ss_virulex_ddi/ddi_main/final_results/evaluation_metrics/metrics_ddi.csv` | Main quantitative comparison across six model settings. |
| `outputs/ss_virulex_ddi/ddi_main/final_results/predictions/predictions_ddi.csv` | Test-set predictions for all six model settings, 87 rows. |
| `outputs/ss_virulex_ddi/ddi_main/final_results/confusion_matrices/` | Per-model confusion matrix CSV files. |
| `outputs/ss_virulex_ddi/ddi_main/final_results/plots/` | Summary plots and plot manifest. |
| `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/` | Original images, SFMOV overlays, concept Grad-CAM overlays, SS-VIRULEX concept-aware overlays, and heatmap manifest for 15 selected cases. |
| `outputs/ss_virulex_ddi/ddi_main/lesion_mask_alignment/` | Folder exists, but no saved lesion-mask-alignment result files were found in the current `ddi_main` run. |
| `data/external/FEDD/ddi_labels/` | FEDD/sDDI-compatible DDI lesion-mask folder exists locally and contains `.npy` labels, but current `ddi_main` saved outputs do not include completed lesion-mask-alignment CSV/JSON artifacts. |

## 3. Experimental Objective

The current experiments test whether SS-VIRULEX can run end-to-end on DDI dermatology images and produce both predictive and interpretable outputs.

The implemented experiment tests the following objectives:

1. Whether DDI dermatology metadata and real DDI/SkinCon concept annotations can be loaded, filtered, aligned, and split into train/test sets.
2. Whether an SVIS-RULEX-style statistical branch can compute 26 statistical descriptors from MobileNetV2 image features.
3. Whether a Med-MICN-style supervised concept branch can learn continuous concept probabilities from real DDI/SkinCon concept labels.
4. Whether statistical descriptors and concept scores can be fused into a single SS-VIRULEX feature representation.
5. Whether augmented ZFMIS can rank and select features from the combined statistical and concept feature pool.
6. Whether interpretable rule-based models can be trained and compared across statistical-only, concept-only, and fused feature settings.
7. Whether the system can generate visual explanation artifacts using SFMOV, concept Grad-CAM salience, and SS-VIRULEX concept-aware overlays.
8. Whether final quantitative metrics, predictions, confusion matrices, rules, feature importance, and plots are saved for thesis reporting.

The current saved outputs do not demonstrate external validation, cross-validation, statistical significance testing, calibration analysis, fairness/subgroup analysis, or completed lesion-mask-alignment evaluation for `ddi_main`.

## 4. Dataset Used for Testing

### Dataset Identity

| Item | Value |
| --- | --- |
| Dataset | Diverse Dermatology Images (DDI) dermatology images |
| Local image root | `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images` |
| Metadata CSV | `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/ddi_metadata_concept.csv` |
| Concept CSV | `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/image.csv` |
| Task | Binary classification |
| Class label 0 | Benign |
| Class label 1 | Malignant |
| Current run | `ddi_main` |
| Main metadata output | `outputs/ss_virulex_ddi/ddi_main/dataset/ddi_metadata.csv` |

### Dataset Counts

Values are taken from `outputs/ss_virulex_ddi/ddi_main/dataset/dataset_summary.json`, `class_counts.json`, and `split_counts.json`.

| Quantity | Value |
| --- | ---: |
| Metadata rows | 656 |
| Concept CSV rows | 3690 |
| Rows after DDI_ID merge | 476 |
| Rows dropped by `Do not consider this image` | 43 |
| Usable rows | 433 |
| Benign rows | 311 |
| Malignant rows | 122 |

### Train/Test Split

The global classifier evaluation uses a stratified 80/20 train/test split with random seed 42.

| Class | Train | Test | Total |
| --- | ---: | ---: | ---: |
| Benign | 249 | 62 | 311 |
| Malignant | 97 | 25 | 122 |
| Total | 346 | 87 | 433 |

The confusion matrices sum to 87 because they are evaluated on the 87-image held-out test set.

### Concept Encoder Split

The concept encoder reuses the DDI train/test split, and internally splits the training portion into a concept-training subset and validation subset. This is recorded in `outputs/ss_virulex_ddi/ddi_main/concept_branch/model/ddi_concept_encoder_manifest.json`.

| Concept encoder split | Rows |
| --- | ---: |
| Training rows | 294 |
| Validation rows | 52 |
| Test rows | 87 |

## 5. Preprocessing and Data Preparation

The following preprocessing steps are implemented and reflected in saved outputs:

1. DDI metadata and DDI/SkinCon concept annotations are merged using `DDI_ID`.
2. Rows marked by the `Do not consider this image` column are removed.
3. Only image files that exist on disk and have supported image extensions are retained.
4. A shared metadata table is created with `image_id`, `image_path`, `class_name`, `true_label`, `label`, `DDI_ID`, `DDI_file`, `disease`, `skin_tone`, and `split`.
5. A stratified train/test split is created with `test_fraction=0.2` and `random_seed=42`.
6. For the statistical branch, images are loaded from the metadata table, resized to 224 x 224, passed through MobileNetV2, and converted into 26 statistical descriptors.
7. For the concept branch, real DDI/SkinCon binary concept labels are exported, MobileNetV2 pooled features are extracted or loaded from cache, features are standardized with `StandardScaler`, and a supervised multi-label concept head is trained.
8. No image augmentation was found in the current DDI training path.
9. ZFMIS and rule-model stages coerce selected numeric feature columns to numeric values and fill missing/invalid values with 0.0 where needed.
10. Concept training explicitly raises an error if requested concept label columns are missing or contain missing values.

## 6. Experimental Pipeline Tested

### 6.1 Concept Semantic Branch and Statistical Branch

#### Statistical Branch

Input:

- `outputs/ss_virulex_ddi/ddi_main/dataset/ddi_metadata.csv`
- DDI images referenced by the `image_path` column.

Processing:

- MobileNetV2 extracts image features.
- The pipeline computes 26 statistical descriptors from the extracted features.

Output:

- `outputs/ss_virulex_ddi/ddi_main/statistical_branch/features/ddi_statistical_features.csv`
- Shape: 433 rows x 33 columns.

Associated metrics:

- No independent statistical-branch-only feature extraction metric is saved.
- Statistical-only classifier metrics are saved later in `metrics_ddi.csv`.

#### Concept Branch

Input:

- `outputs/ss_virulex_ddi/ddi_main/dataset/ddi_metadata.csv`
- `outputs/ss_virulex_ddi/ddi_main/concept_branch/labels/ddi_concept_labels.csv`
- DDI/SkinCon concept labels from `image.csv`.

Processing:

- MobileNetV2 features are extracted and cached.
- Features are standardized.
- A Keras multi-label concept encoder is trained.
- The encoder outputs 13 continuous concept probabilities.
- Binary concept labels are generated by thresholding probabilities at 0.5.

Outputs:

- `concept_branch/labels/ddi_concept_labels.csv`, 433 rows x 33 columns.
- `concept_branch/concept_scores/ddi_concept_outputs.csv`, 433 rows x 33 columns.
- `concept_branch/embeddings/mobilenet_features.npy`.
- `concept_branch/embeddings/mobilenet_features_index.csv`.
- `concept_branch/model/ddi_concept_encoder.keras`.
- `concept_branch/model/feature_scaler.pkl`.
- `concept_branch/model/ddi_concept_encoder_manifest.json`.
- `concept_branch/metrics/ddi_concept_training_metrics.csv`.
- `concept_branch/metrics/training_history.csv`.

The concept branch is supervised by real DDI/SkinCon concept labels. The saved safety checks confirm that malignant/benign class labels are not used to generate concept scores.

### 6.2 ZFMIS Stage

Role:

- Augmented ZFMIS ranks the combined pool of statistical descriptors and continuous concept scores.

Inputs:

- `outputs/ss_virulex_ddi/ddi_main/fusion/fused_features_ddi.csv`.

Processing:

- Candidate features are statistical features plus concept score columns.
- Zero-fraction values are computed.
- Mutual information scores with the class label are computed.
- Features are ranked.
- Top-k features are selected using `top_k=12`.

Outputs:

- `outputs/ss_virulex_ddi/ddi_main/zfmis/zfmis_ranking_ddi.csv`, 38 candidate feature rows.
- `outputs/ss_virulex_ddi/ddi_main/zfmis/selected_features_ddi.csv`, 433 rows x 19 columns.

Current ZFMIS outcome:

- Total candidate features: 38.
- Selected features: 12.
- Selected statistical features: 11.
- Selected concept-score features: 1.

### 6.3 Rule-Based Modeling Stage

Inputs:

- Fused feature table.
- ZFMIS-selected feature table.
- Train/test split from metadata.

Models compared:

1. SVIS statistical-only Decision Tree.
2. Concept-only Decision Tree.
3. SS-VIRULEX fused Decision Tree.
4. SVIS statistical-only RuleFit.
5. Concept-only RuleFit.
6. SS-VIRULEX fused RuleFit.

Decision Tree configuration:

- Criterion: entropy.
- Maximum depth: 10.
- Minimum samples per leaf: 4.
- Random seed: 42.

RuleFit configuration:

- `imodels.RuleFitClassifier`.
- Separate Python executable: `.venv310-rulefit/bin/python`.
- `n_estimators=100`.
- `tree_size=4`.
- `max_rules=100`.

Outputs:

- Rule inputs under `rule_based_modeling/inputs/`.
- Decision Tree rule text under `rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt`.
- RuleFit rule text and CSVs under `rule_based_modeling/generated_rules/`.
- RuleFit logs under `rule_based_modeling/logs/`.
- Model comparison metrics under `final_results/evaluation_metrics/metrics_ddi.csv`.
- Predictions under `final_results/predictions/predictions_ddi.csv`.
- Confusion matrices under `final_results/confusion_matrices/`.
- Feature importance under `final_results/feature_importance/feature_importance_ddi.csv`.

RuleFit logs were inspected for the current run. No traceback was found in the three RuleFit log files.

### 6.4 SFMOV Stage

Inputs:

- DDI images.
- Prediction rows selected for heatmap visualization.
- Fused features and top concept scores.
- Trained concept encoder model.

Processing:

- A baseline SFMOV-style image-statistical heatmap is generated.
- A concept-specific Grad-CAM salience map is generated from the trained DDI concept encoder.
- The final SS-VIRULEX concept-aware heatmap combines the SFMOV map with concept salience and concept score.

Outputs:

- `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/original/`
- `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/sfmov/`
- `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/concept_gradcam/`
- `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/ss_virulex_concept_aware/`
- `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/heatmap_cases_ddi.csv`

Current heatmap output count:

| Heatmap output type | File count |
| --- | ---: |
| Original images | 15 |
| SFMOV overlays | 15 |
| Concept Grad-CAM salience overlays | 15 |
| SS-VIRULEX concept-aware overlays | 15 |

### 6.5 Final Prediction and Evaluation Stage

Final predictions are produced by the six trained rule-based model settings on the held-out test set.

Main files:

- Computation location: `ss_virulex/ddi_experiment.py`, `_train_ddi_model_comparison`.
- Metrics: `outputs/ss_virulex_ddi/ddi_main/final_results/evaluation_metrics/metrics_ddi.csv`.
- Predictions: `outputs/ss_virulex_ddi/ddi_main/final_results/predictions/predictions_ddi.csv`.
- Confusion matrices: `outputs/ss_virulex_ddi/ddi_main/final_results/confusion_matrices/`.
- Summary plots: `outputs/ss_virulex_ddi/ddi_main/final_results/plots/`.

The final prediction file contains 87 rows, matching the held-out test set size.

## 7. Evaluation Metrics Used

### Classification Metrics

Computed in `ss_virulex/ddi_experiment.py` by `_metrics_row`.

Saved in:

- `outputs/ss_virulex_ddi/ddi_main/final_results/evaluation_metrics/metrics_ddi.csv`
- `outputs/ss_virulex_ddi/ddi_main/rule_based_modeling/metrics/model_comparison_metrics_ddi.csv`

Metrics:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- ROC-AUC when probability scores are available.
- Confusion matrix.

### Concept Encoder Metrics

Computed in `ss_virulex/ddi_concept_training.py`.

Saved in:

- `outputs/ss_virulex_ddi/ddi_main/concept_branch/metrics/ddi_concept_training_metrics.csv`
- `outputs/ss_virulex_ddi/ddi_main/concept_branch/metrics/ddi_concept_encoder_metrics.csv`

Metrics:

- Per-concept accuracy.
- Per-concept precision.
- Per-concept recall.
- Per-concept F1-score.
- Per-concept AUC where computable.

Training history metrics:

- Binary accuracy.
- Loss.
- Validation binary accuracy.
- Validation loss.

Saved in:

- `outputs/ss_virulex_ddi/ddi_main/concept_branch/metrics/training_history.csv`

### ZFMIS Metrics

Saved in:

- `outputs/ss_virulex_ddi/ddi_main/zfmis/zfmis_ranking_ddi.csv`

Metrics:

- Zero fraction.
- Mutual information score.
- Rank.
- Selected flag.

### Visual Explanation Metrics

For the current `ddi_main` saved outputs, no quantitative visual explanation metric CSVs were found. Heatmaps are saved as qualitative visual artifacts.

The codebase implements optional lesion-mask-alignment metrics in `ss_virulex/ddi_mask_alignment.py`, including IoU, Dice, precision, coverage, pointing-game hit, center-of-mass hit, salience mass inside mask, inside/outside contrast, and pixel AUC. However, the current `outputs/ss_virulex_ddi/ddi_main/lesion_mask_alignment/` folder contains no saved CSV or JSON result files, so those metrics are not available for this saved experiment.

## 8. Quantitative Results

### 8.1 Main Model Comparison Results

Source: `outputs/ss_virulex_ddi/ddi_main/final_results/evaluation_metrics/metrics_ddi.csv`.

| model | accuracy | precision_macro | recall_macro | f1_macro | auc | confusion_matrix |
| --- | --- | --- | --- | --- | --- | --- |
| svis_statistical_only_decision_tree | 0.574713 | 0.423913 | 0.439032 | 0.428546 | 0.467097 | [[47, 15], [22, 3]] |
| concept_only_decision_tree | 0.655172 | 0.527778 | 0.519355 | 0.513060 | 0.530968 | [[52, 10], [20, 5]] |
| ss_virulex_fused_decision_tree | 0.632184 | 0.530303 | 0.527097 | 0.527174 | 0.524839 | [[48, 14], [18, 7]] |
| svis_statistical_only_rulefit | 0.632184 | 0.530303 | 0.527097 | 0.527174 | 0.590323 | [[48, 14], [18, 7]] |
| concept_only_rulefit | 0.666667 | 0.541585 | 0.527419 | 0.520798 | 0.583226 | [[53, 9], [20, 5]] |
| ss_virulex_fused_rulefit | 0.689655 | 0.599034 | 0.579355 | 0.582993 | 0.593548 | [[52, 10], [17, 8]] |

Current best model by macro F1:

- `ss_virulex_fused_rulefit`
- Macro F1: 0.582993

Current best model by accuracy:

- `ss_virulex_fused_rulefit`
- Accuracy: 0.689655

Current best model by AUC:

- `ss_virulex_fused_rulefit`
- AUC: 0.593548

### 8.2 Confusion Matrix Summary

Class mapping from `dataset/ddi_metadata.csv`:

- `0 = Benign`
- `1 = Malignant`

Source: `metrics_ddi.csv` and `final_results/confusion_matrices/*.csv`.

| model | true_benign_pred_benign | true_benign_pred_malignant | true_malignant_pred_benign | true_malignant_pred_malignant |
| --- | --- | --- | --- | --- |
| svis_statistical_only_decision_tree | 47 | 15 | 22 | 3 |
| concept_only_decision_tree | 52 | 10 | 20 | 5 |
| ss_virulex_fused_decision_tree | 48 | 14 | 18 | 7 |
| svis_statistical_only_rulefit | 48 | 14 | 18 | 7 |
| concept_only_rulefit | 53 | 9 | 20 | 5 |
| ss_virulex_fused_rulefit | 52 | 10 | 17 | 8 |

Interpretation supported by the matrices:

- All models perform better on the majority benign class than on the minority malignant class.
- The best current malignant-class true positive count is from `ss_virulex_fused_rulefit`, which correctly predicts 8 of 25 malignant test cases.
- False negatives remain substantial. For `ss_virulex_fused_rulefit`, 17 malignant cases are predicted as benign.

### 8.3 Class-Wise Performance Derived From Saved Confusion Matrices

This table is derived from the saved confusion matrices, not from a separate class-wise metrics CSV.

| model | class | precision | recall | f1 | support | tp | fp | fn | tn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| svis_statistical_only_decision_tree | Benign | 0.681159 | 0.758065 | 0.717557 | 62 | 47 | 22 | 15 | 3 |
| svis_statistical_only_decision_tree | Malignant | 0.166667 | 0.120000 | 0.139535 | 25 | 3 | 15 | 22 | 47 |
| concept_only_decision_tree | Benign | 0.722222 | 0.838710 | 0.776119 | 62 | 52 | 20 | 10 | 5 |
| concept_only_decision_tree | Malignant | 0.333333 | 0.200000 | 0.250000 | 25 | 5 | 10 | 20 | 52 |
| ss_virulex_fused_decision_tree | Benign | 0.727273 | 0.774194 | 0.750000 | 62 | 48 | 18 | 14 | 7 |
| ss_virulex_fused_decision_tree | Malignant | 0.333333 | 0.280000 | 0.304348 | 25 | 7 | 14 | 18 | 48 |
| svis_statistical_only_rulefit | Benign | 0.727273 | 0.774194 | 0.750000 | 62 | 48 | 18 | 14 | 7 |
| svis_statistical_only_rulefit | Malignant | 0.333333 | 0.280000 | 0.304348 | 25 | 7 | 14 | 18 | 48 |
| concept_only_rulefit | Benign | 0.726027 | 0.854839 | 0.785185 | 62 | 53 | 20 | 9 | 5 |
| concept_only_rulefit | Malignant | 0.357143 | 0.200000 | 0.256410 | 25 | 5 | 9 | 20 | 53 |
| ss_virulex_fused_rulefit | Benign | 0.753623 | 0.838710 | 0.793893 | 62 | 52 | 17 | 10 | 8 |
| ss_virulex_fused_rulefit | Malignant | 0.444444 | 0.320000 | 0.372093 | 25 | 8 | 10 | 17 | 52 |

### 8.4 Concept Encoder Results

Source: `outputs/ss_virulex_ddi/ddi_main/concept_branch/metrics/ddi_concept_training_metrics.csv`.

| target | accuracy | precision | recall | f1 | auc | label_source |
| --- | --- | --- | --- | --- | --- | --- |
| Vesicle | 0.988506 | 0.000000 | 0.000000 | 0.000000 | 0.197674 | real SkinCon/DDI concept label |
| Papule | 0.609195 | 0.363636 | 0.285714 | 0.320000 | 0.498184 | real SkinCon/DDI concept label |
| Exudate | 0.942529 | 0.000000 | 0.000000 | 0.000000 | 0.500000 | real SkinCon/DDI concept label |
| Fissure | 0.988506 | 0.000000 | 0.000000 | 0.000000 | 0.186047 | real SkinCon/DDI concept label |
| Xerosis | 1.000000 | 0.000000 | 0.000000 | 0.000000 |  | real SkinCon/DDI concept label |
| Warty/Papillomatous | 0.988506 | 0.000000 | 0.000000 | 0.000000 | 0.813953 | real SkinCon/DDI concept label |
| Brown(Hyperpigmentation) | 0.701149 | 0.181818 | 0.105263 | 0.133333 | 0.520898 | real SkinCon/DDI concept label |
| Translucent | 1.000000 | 0.000000 | 0.000000 | 0.000000 |  | real SkinCon/DDI concept label |
| White(Hypopigmentation) | 0.965517 | 0.000000 | 0.000000 | 0.000000 | 0.547619 | real SkinCon/DDI concept label |
| Erythema | 0.666667 | 0.691358 | 0.933333 | 0.794326 | 0.501852 | real SkinCon/DDI concept label |
| Wheal | 1.000000 | 0.000000 | 0.000000 | 0.000000 |  | real SkinCon/DDI concept label |
| Pigmented | 1.000000 | 0.000000 | 0.000000 | 0.000000 |  | real SkinCon/DDI concept label |
| Cyst | 1.000000 | 0.000000 | 0.000000 | 0.000000 |  | real SkinCon/DDI concept label |

Mean concept metrics across concepts:

| Metric | Mean |
| --- | ---: |
| Accuracy | 0.911583 |
| Precision | 0.095139 |
| Recall | 0.101870 |
| F1 | 0.095974 |
| AUC, excluding unavailable AUC values | 0.470778 |

Important interpretation:

- High accuracy for rare concepts should not be overinterpreted because several concepts have zero precision, zero recall, and zero F1.
- `Erythema` is the strongest concept by F1 in the current saved concept metrics, with F1 = 0.794326.
- Several concept AUC values are unavailable, most likely because the test split does not contain both positive and negative examples for those concepts.

### 8.5 Concept Encoder Training History

Source: `outputs/ss_virulex_ddi/ddi_main/concept_branch/metrics/training_history.csv`.

| epoch | binary_accuracy | loss | val_binary_accuracy | val_loss |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.659602 | 0.623051 | 0.852071 | 0.394455 |
| 2 | 0.906070 | 0.249545 | 0.877219 | 0.313122 |
| 3 | 0.932234 | 0.165601 | 0.875740 | 0.320745 |
| 4 | 0.953689 | 0.118957 | 0.877219 | 0.329760 |
| 5 | 0.967033 | 0.095930 | 0.871302 | 0.346522 |
| 6 | 0.978284 | 0.070791 | 0.875740 | 0.363455 |
| 7 | 0.986133 | 0.053401 | 0.877219 | 0.383280 |
| 8 | 0.989273 | 0.045969 | 0.877219 | 0.404453 |

The model manifest records `epochs_requested=30` and `epochs_ran=8`, indicating early stopping stopped training before epoch 30.

### 8.6 ZFMIS Feature Ranking

Source: `outputs/ss_virulex_ddi/ddi_main/zfmis/zfmis_ranking_ddi.csv`.

| feature | feature_type | zero_fraction | mutual_info_score | rank | selected |
| --- | --- | --- | --- | --- | --- |
| stat_mean | statistical | 0.000000 | 0.053874 | 1 | True |
| stat_autocorrelation | statistical | 0.000000 | 0.037810 | 2 | True |
| stat_iqr | statistical | 0.000000 | 0.033897 | 3 | True |
| stat_max | statistical | 0.000000 | 0.032601 | 4 | True |
| stat_range | statistical | 0.000000 | 0.032601 | 5 | True |
| stat_entropy | statistical | 0.000000 | 0.025095 | 6 | True |
| stat_shannon_entropy | statistical | 0.000000 | 0.025095 | 7 | True |
| stat_percentile_25 | statistical | 0.496536 | 0.024764 | 8 | True |
| stat_kurtosis | statistical | 0.000000 | 0.021394 | 9 | True |
| stat_mean_abs_dev | statistical | 0.000000 | 0.017105 | 10 | True |
| concept_Warty_Papillomatous_score | concept_score | 0.000000 | 0.015323 | 11 | True |
| stat_std | statistical | 0.000000 | 0.014874 | 12 | True |
| stat_std_error_mean | statistical | 0.000000 | 0.014874 | 13 | False |
| stat_contrast | statistical | 0.000000 | 0.014367 | 14 | False |
| stat_variance | statistical | 0.000000 | 0.014367 | 15 | False |
| stat_geometric_mean | statistical | 0.000000 | 0.014208 | 16 | False |
| stat_percentile_75 | statistical | 0.000000 | 0.014036 | 17 | False |
| concept_Wheal_score | concept_score | 0.000000 | 0.011437 | 18 | False |
| concept_Papule_score | concept_score | 0.000000 | 0.006708 | 19 | False |
| concept_Fissure_score | concept_score | 0.000000 | 0.004406 | 20 | False |

The top selected concept-score feature is `concept_Warty_Papillomatous_score`, ranked 11th.

### 8.7 Feature Importance Results

Source: `outputs/ss_virulex_ddi/ddi_main/final_results/feature_importance/feature_importance_ddi.csv`.

Top features for the fused Decision Tree:

| feature | importance_score |
| --- | ---: |
| stat_autocorrelation | 0.194072 |
| stat_mean | 0.193003 |
| concept_Warty_Papillomatous_score | 0.156127 |
| stat_std | 0.144287 |
| stat_entropy | 0.097823 |
| stat_range | 0.084370 |
| stat_shannon_entropy | 0.074675 |
| stat_max | 0.020529 |
| stat_mean_abs_dev | 0.017788 |
| stat_kurtosis | 0.017326 |

Top features for the fused RuleFit model:

| feature | importance_score |
| --- | ---: |
| stat_mean | 9.815402 |
| stat_std | 8.529925 |
| stat_autocorrelation | 8.266906 |
| stat_iqr | 7.036361 |
| stat_mean_abs_dev | 5.566700 |
| stat_max | 5.303109 |
| concept_Warty_Papillomatous_score | 5.172683 |
| stat_range | 4.591386 |
| stat_kurtosis | 3.298716 |
| stat_percentile_25 | 3.095820 |

Interpretation:

- The fused models use both statistical and concept-derived features.
- In the current run, statistical features dominate the selected feature set and feature-importance ranking.
- The concept feature `concept_Warty_Papillomatous_score` appears in both ZFMIS-selected features and fused model importance outputs.

### 8.8 Prediction Output Summary

Source: `outputs/ss_virulex_ddi/ddi_main/final_results/predictions/predictions_ddi.csv`.

Prediction file shape:

- Rows: 87.
- Columns: 15.

Prediction count by model:

| prediction_column | predicted_0 | predicted_1 |
| --- | ---: | ---: |
| svis_statistical_only_decision_tree_prediction | 69 | 18 |
| concept_only_decision_tree_prediction | 72 | 15 |
| ss_virulex_fused_decision_tree_prediction | 66 | 21 |
| svis_statistical_only_rulefit_prediction | 66 | 21 |
| concept_only_rulefit_prediction | 73 | 14 |
| ss_virulex_fused_rulefit_prediction | 69 | 18 |

The prediction distributions show that all models predict more benign labels than malignant labels, consistent with the class imbalance and confusion matrices.

### 8.9 SFMOV and Visual Explanation Quantitative Metrics

Quantitative results for SFMOV heatmap quality were not found in the current saved outputs.

Quantitative results for lesion-mask-aligned attribution evaluation were not found in the current saved `ddi_main` outputs. Although `ss_virulex/ddi_mask_alignment.py` implements the evaluation and the local FEDD/sDDI mask folder exists, the structured folder `outputs/ss_virulex_ddi/ddi_main/lesion_mask_alignment/` contains no saved evaluation CSV or JSON files at the time of this report.

## 9. Qualitative Results and Generated Visual Outputs

### 9.1 Summary Plots

Source: `outputs/ss_virulex_ddi/ddi_main/final_results/plots/plot_manifest.csv`.

| plot_name | plot_path |
| --- | --- |
| metric_comparison_bar_chart.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/metric_comparison_bar_chart.png |
| confusion_matrix_concept_only_decision_tree.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_concept_only_decision_tree.png |
| confusion_matrix_concept_only_rulefit.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_concept_only_rulefit.png |
| confusion_matrix_ss_virulex_fused_decision_tree.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_ss_virulex_fused_decision_tree.png |
| confusion_matrix_ss_virulex_fused_rulefit.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_ss_virulex_fused_rulefit.png |
| confusion_matrix_svis_statistical_only_decision_tree.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_svis_statistical_only_decision_tree.png |
| confusion_matrix_svis_statistical_only_rulefit.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_svis_statistical_only_rulefit.png |
| confusion_matrix_heatmaps.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_heatmaps.png |
| feature_importance_top15.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/feature_importance_top15.png |
| zfmis_ranking_top20.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/zfmis_ranking_top20.png |
| concept_encoder_performance.png | outputs/ss_virulex_ddi/ddi_main/final_results/plots/concept_encoder_performance.png |

These plots are useful for Chapter 4 as figures showing model comparison, confusion matrices, feature importance, ZFMIS ranking, and concept encoder performance.

### 9.2 Heatmap and Visual Explanation Artifacts

Source: `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/heatmap_cases_ddi.csv`.

The current run produced 15 visual explanation cases. All 15 use the `mobilenetv2_concept_gradcam` salience method.

| image_id | true_label | predicted_label | top_concept | top_concept_score | salience_method | salience_error |
| --- | --- | --- | --- | --- | --- | --- |
| ddi_000062 | 0 | 0 | Erythema | 0.766930 | mobilenetv2_concept_gradcam |  |
| ddi_000084 | 0 | 0 | Erythema | 0.798580 | mobilenetv2_concept_gradcam |  |
| ddi_000124 | 0 | 0 | Erythema | 0.799522 | mobilenetv2_concept_gradcam |  |
| ddi_000127 | 0 | 0 | Papule | 0.740543 | mobilenetv2_concept_gradcam |  |
| ddi_000181 | 0 | 0 | Erythema | 0.912656 | mobilenetv2_concept_gradcam |  |
| ddi_000068 | 1 | 1 | Erythema | 0.949624 | mobilenetv2_concept_gradcam |  |
| ddi_000125 | 1 | 1 | Erythema | 0.678370 | mobilenetv2_concept_gradcam |  |
| ddi_000369 | 1 | 1 | Erythema | 0.775652 | mobilenetv2_concept_gradcam |  |
| ddi_000555 | 1 | 1 | Erythema | 0.683131 | mobilenetv2_concept_gradcam |  |
| ddi_000566 | 1 | 1 | Erythema | 0.769613 | mobilenetv2_concept_gradcam |  |
| ddi_000141 | 0 | 1 | Erythema | 0.780488 | mobilenetv2_concept_gradcam |  |
| ddi_000196 | 0 | 1 | Erythema | 0.965718 | mobilenetv2_concept_gradcam |  |
| ddi_000267 | 0 | 1 | Erythema | 0.801400 | mobilenetv2_concept_gradcam |  |
| ddi_000270 | 0 | 1 | Erythema | 0.715069 | mobilenetv2_concept_gradcam |  |
| ddi_000311 | 0 | 1 | Erythema | 0.852150 | mobilenetv2_concept_gradcam |  |

Heatmap case selection summary:

- 15 rows in heatmap manifest.
- 10 true benign cases and 5 true malignant cases.
- 5 predicted benign cases and 10 predicted malignant cases for the selected heatmap cases.
- 15 original images.
- 15 SFMOV overlays.
- 15 concept Grad-CAM overlays.
- 15 SS-VIRULEX concept-aware overlays.

Purpose of visual outputs:

- Original images support qualitative inspection.
- SFMOV overlays show statistical visual explanation maps.
- Concept Grad-CAM overlays show concept-specific model salience from the trained concept encoder.
- SS-VIRULEX concept-aware overlays combine SFMOV evidence with concept salience.

No clinical diagnosis should be inferred from these overlays.

## 10. Visual Explanation Results and Their Current Scope

The current DDI visual explanation implementation uses:

- SFMOV-style image-statistical heatmaps.
- Concept-specific Grad-CAM salience maps from `ConceptGradCAMSalience`.
- SS-VIRULEX concept-aware heatmaps created by weighting/fusing SFMOV with concept salience and concept score.

The concept-specific Grad-CAM maps are computed from the trained DDI concept encoder. Specifically, the implementation rebuilds the MobileNetV2 convolutional pathway, applies the saved scaler and concept head, and differentiates a named concept probability with respect to the last convolutional feature map.

Current saved visual explanation outputs are computational attribution maps. They are not expert-validated pixel-level dermatology segmentations.

The current run does not contain saved lesion-mask-alignment evaluation results. The code for lesion-mask alignment exists, and a local FEDD/sDDI mask folder exists, but no completed `per_image_mask_alignment_ddi.csv`, `summary_mask_alignment_ddi.csv`, or `mask_alignment_manifest.json` was found under `outputs/ss_virulex_ddi/ddi_main/lesion_mask_alignment/`.

Thesis-safe wording:

> The current SS-VIRULEX implementation produces model-derived SFMOV, concept Grad-CAM, and concept-aware attribution maps. These maps indicate image regions that influenced the statistical and concept-aware explanation pipeline, but they are not expert-validated clinical segmentations or diagnostic annotations.

## 11. Rule-Based Interpretability Outputs

The current implementation produces human-readable rules for both Decision Tree and RuleFit models.

Rule outputs:

- `outputs/ss_virulex_ddi/ddi_main/rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt`
- `outputs/ss_virulex_ddi/ddi_main/rule_based_modeling/generated_rules/rulefit_rules_ddi.txt`
- Per-setting RuleFit rule files:
  - `rulefit_rules_ddi_svis_statistical_only.txt`
  - `rulefit_rules_ddi_concept_only.txt`
  - `rulefit_rules_ddi_ss_virulex_fused.txt`

Representative fused Decision Tree rules from the saved summary report:

- `IF stat_std <= 0.6589 AND stat_entropy <= 6.5116 AND stat_mean <= 0.4511 AND stat_autocorrelation <= 0.0274 AND stat_mean <= 0.4091 AND stat_mean <= 0.3962 AND stat_mean <= 0.3804 AND stat_entropy <= 6.1499 AND stat_autocorrelation <= -0.0341 AND stat_mean_abs_dev <= 0.3746 THEN 1  # support=1`
- `IF stat_std <= 0.6589 AND stat_entropy <= 6.5116 AND stat_mean <= 0.4511 AND stat_autocorrelation <= 0.0274 AND stat_mean <= 0.4091 AND stat_mean <= 0.3962 AND stat_mean <= 0.3804 AND stat_entropy <= 6.1499 AND stat_autocorrelation <= -0.0341 AND stat_mean_abs_dev > 0.3746 THEN 0  # support=1`

Representative fused RuleFit rules from the saved summary report:

- `IF concept_Warty_Papillomatous_score <= 0.06118 and stat_iqr <= 0.87582 THEN class_score += -3.080122  # importance=1.511783`
- `IF stat_std > 0.71343 and stat_max <= 4.29516 and stat_range <= 4.42662 THEN class_score += -4.094013  # importance=0.884903`
- `IF stat_autocorrelation > -0.01225 and stat_std > 0.63157 and stat_iqr <= 0.80959 and stat_max > 4.29845 and stat_range <= 4.86955 THEN class_score += -2.154686  # importance=0.738231`

Interpretability significance:

- The statistical-only rules use image-derived statistical descriptors.
- The concept-only rules use named concept score and label features.
- The fused rules can include both statistical descriptors and named concept features, which supports the core SS-VIRULEX aim of combining statistical and semantic interpretability.

## 12. End-to-End Pipeline Verification

The current saved outputs indicate that the core DDI pipeline ran end-to-end.

Successfully executed stages:

| Stage | Evidence |
| --- | --- |
| Run configuration captured | `config/run_config.json`, `config/arguments.txt` |
| Dataset preparation completed | `dataset/ddi_metadata.csv`, dataset JSON summaries |
| Statistical feature branch completed | `statistical_branch/features/ddi_statistical_features.csv`, 433 rows |
| Concept label export completed | `concept_branch/labels/ddi_concept_labels.csv`, 433 rows |
| Concept encoder training completed | Keras model, scaler, manifest, concept metrics, and training history |
| Feature fusion completed | `fusion/fused_features_ddi.csv`, 433 rows x 62 columns |
| ZFMIS completed | `zfmis/zfmis_ranking_ddi.csv`, `zfmis/selected_features_ddi.csv` |
| Decision Tree evaluation completed | Decision Tree metrics, rules, predictions, confusion matrices |
| RuleFit evaluation completed | RuleFit metrics, rules, predictions, logs with no tracebacks |
| Final metrics saved | `final_results/evaluation_metrics/metrics_ddi.csv` |
| Final predictions saved | `final_results/predictions/predictions_ddi.csv` |
| Confusion matrices saved | `final_results/confusion_matrices/*.csv` |
| Summary plots saved | `final_results/plots/*.png` |
| Heatmaps saved | `visual_explanations/heatmaps/` |
| Safety checks saved | `final_results/safety_checks_ddi.json` |
| Summary report saved | `final_results/summary_report.md` |

Incomplete or not currently represented by saved outputs:

- Lesion-mask-alignment outputs are not present in the current `ddi_main` run.
- No external validation dataset output was found.
- No cross-validation output was found.
- No statistical significance testing output was found.
- No calibration output was found.
- No subgroup/fairness output was found.
- No expert-validated pixel-level concept segmentation output was found.

## 13. Output Files Generated by the Experiment

| Artifact type | Produced by stage | Path | Purpose | Useful for Chapter 4 |
| --- | --- | --- | --- | --- |
| Run configuration | Configuration | `outputs/ss_virulex_ddi/ddi_main/config/run_config.json` | Reproducibility and parameter reporting | Yes |
| Run command | Configuration | `outputs/ss_virulex_ddi/ddi_main/config/arguments.txt` | Exact command used | Yes |
| Dataset metadata | Dataset preparation | `outputs/ss_virulex_ddi/ddi_main/dataset/ddi_metadata.csv` | Shared source of truth for all branches | Yes |
| Dataset summaries | Dataset preparation | `outputs/ss_virulex_ddi/ddi_main/dataset/*.json` | Dataset counts, dropped rows, split counts | Yes |
| Statistical features | Statistical branch | `statistical_branch/features/ddi_statistical_features.csv` | SVIS-style 26 statistical descriptors | Yes |
| Concept labels | Concept branch | `concept_branch/labels/ddi_concept_labels.csv` | Real DDI/SkinCon concept supervision | Yes |
| Concept scores | Concept branch | `concept_branch/concept_scores/ddi_concept_outputs.csv` | Continuous learned concept probabilities | Yes |
| Concept model | Concept branch | `concept_branch/model/ddi_concept_encoder.keras` | Saved concept encoder | Useful for reproducibility |
| Concept scaler | Concept branch | `concept_branch/model/feature_scaler.pkl` | Saved feature scaler | Useful for reproducibility |
| Concept manifest | Concept branch | `concept_branch/model/ddi_concept_encoder_manifest.json` | Concept training provenance | Yes |
| Concept metrics | Concept branch | `concept_branch/metrics/ddi_concept_training_metrics.csv` | Per-concept performance | Yes |
| Training history | Concept branch | `concept_branch/metrics/training_history.csv` | Loss and binary accuracy across epochs | Yes |
| Fused features | Fusion | `fusion/fused_features_ddi.csv` | Combined statistical and concept feature table | Yes |
| ZFMIS ranking | ZFMIS | `zfmis/zfmis_ranking_ddi.csv` | Feature rank, MI score, selected flag | Yes |
| Selected features | ZFMIS | `zfmis/selected_features_ddi.csv` | Model-ready selected feature table | Yes |
| Rule inputs | Rule modeling | `rule_based_modeling/inputs/*.csv` | Per-setting inputs for RuleFit | Possibly |
| Decision Tree rules | Rule modeling | `rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt` | Human-readable decision paths | Yes |
| RuleFit rules | Rule modeling | `rule_based_modeling/generated_rules/rulefit_rules_ddi*.txt` and `.csv` | Human-readable sparse additive rules | Yes |
| RuleFit logs | Rule modeling | `rule_based_modeling/logs/*.log` | RuleFit execution evidence | Possibly |
| Metrics | Final evaluation | `final_results/evaluation_metrics/metrics_ddi.csv` | Main classification result table | Yes |
| Predictions | Final evaluation | `final_results/predictions/predictions_ddi.csv` | Per-test-image predictions | Yes |
| Confusion matrices | Final evaluation | `final_results/confusion_matrices/*.csv` | Per-model confusion matrices | Yes |
| Feature importance | Final evaluation | `final_results/feature_importance/feature_importance_ddi.csv` | Feature drivers for models | Yes |
| Summary plots | Final reporting | `final_results/plots/*.png` | Thesis-ready visual summaries | Yes |
| Heatmap images | Visual explanations | `visual_explanations/heatmaps/*/*.png` | Qualitative visual explanations | Yes, with cautious wording |
| Heatmap manifest | Visual explanations | `visual_explanations/heatmaps/heatmap_cases_ddi.csv` | Metadata for visual explanation cases | Yes |
| Safety checks | Final reporting | `final_results/safety_checks_ddi.json` | Leakage and reproducibility checks | Yes |
| Summary report | Final reporting | `final_results/summary_report.md` | Concise run report | Yes |
| Lesion-mask alignment folder | Optional attribution evaluation | `lesion_mask_alignment/` | Empty in current saved run | Mention as not available |

## 14. Main Findings From the Current Testing

The current saved experiment supports the following findings:

1. The DDI version of SS-VIRULEX runs end-to-end on 433 usable dermatology images.
2. The pipeline produces a stratified 80/20 split with 346 training images and 87 test images.
3. The statistical branch successfully computes SVIS-style statistical features from MobileNetV2 image representations.
4. The concept branch trains a supervised DDI concept encoder from real DDI/SkinCon concept labels and saves continuous concept probabilities.
5. The fused feature table combines statistical descriptors and concept scores for all 433 images.
6. ZFMIS ranks 38 candidate features and selects 12 features, including 11 statistical features and 1 concept-score feature.
7. Six rule-based model settings are trained/evaluated: statistical-only, concept-only, and fused versions of Decision Tree and RuleFit.
8. The best saved model by accuracy, macro F1, and AUC is `ss_virulex_fused_rulefit`.
9. The confusion matrices show stronger performance on the benign class than on the malignant class, reflecting the dataset imbalance and the difficulty of detecting the minority malignant class.
10. The fused RuleFit model has the best malignant recall among the saved models, but malignant recall remains low at 0.320000.
11. The pipeline produces human-readable Decision Tree and RuleFit rules.
12. The pipeline produces visual explanation artifacts: original images, SFMOV overlays, concept Grad-CAM salience overlays, and SS-VIRULEX concept-aware overlays.
13. Summary plots exist for metrics, confusion matrices, feature importance, ZFMIS ranking, and concept encoder performance.

## 15. Limitations of the Current Testing

The following limitations are visible from the implementation and saved outputs:

1. The experiment uses one dataset only: DDI dermatology images.
2. No external validation dataset results were found.
3. No cross-validation results were found.
4. The dataset is imbalanced: 311 benign images and 122 malignant images.
5. The held-out test set is imbalanced: 62 benign and 25 malignant images.
6. Malignant-class recall remains low across all saved models.
7. Several concept labels appear rare or difficult, leading to concept metrics with high accuracy but zero precision, recall, and F1 for many concepts.
8. No statistical significance tests were found.
9. No confidence intervals were found.
10. No calibration analysis was found.
11. No subgroup/fairness analysis by skin tone, disease group, or other metadata was found in saved outputs.
12. No completed lesion-mask-alignment result files were found for `ddi_main`, despite the existence of an implementation and a local FEDD/sDDI mask folder.
13. No expert-validated pixel-level concept segmentation output was found.
14. Visual explanations are computational attribution maps, not clinical diagnoses or expert clinical annotations.
15. The local Med-MICN repository does not provide an official pretrained Med-MICN checkpoint; the concept branch is a local supervised Med-MICN-style concept encoder.

## 16. Suggested Structure for Thesis Chapter 4

Suggested Chapter 4 structure:

1. Introduction to Testing and Evaluation.
2. Experimental Environment and Run Configuration.
3. Dataset Preparation Results.
4. Train/Test Split and Class Distribution.
5. Statistical and Concept Branch Output Verification.
6. Concept Encoder Training Results.
7. ZFMIS Feature Ranking and Selected Features.
8. Rule-Based Model Evaluation.
9. Confusion Matrix Analysis.
10. Feature Importance and Rule Interpretability.
11. Visual Explanation Outputs.
12. Generated Plots and Qualitative Figures.
13. Safety and Reproducibility Checks.
14. Limitations of the Current Testing.
15. Summary of Findings.

## 17. Information That Claude Should Use When Writing Chapter 4

### Facts That Must Be Included

- The current run is `ddi_main`.
- The run command saved in `arguments.txt` is:
  - `python -m ss_virulex.run_ddi_experiment --run-name ddi_main --full-dataset --rulefit-python .venv310-rulefit/bin/python`
- The dataset is DDI dermatology images from `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images`.
- Source files are `ddi_metadata_concept.csv` and `image.csv`.
- Metadata rows: 656.
- Concept CSV rows: 3690.
- Rows after DDI_ID merge: 476.
- Rows dropped by `Do not consider this image`: 43.
- Usable images: 433.
- Class counts: 311 benign, 122 malignant.
- Train/test split: 346 train, 87 test.
- Test set: 62 benign, 25 malignant.
- Concept encoder split: 294 train, 52 validation, 87 test.
- The concept branch uses real DDI/SkinCon labels and does not use malignant/benign class labels to generate concept scores.
- The safety check confirms no proxy concept scores, no random concept scores, and no class-label leakage into concept score generation.
- RuleFit ran through `.venv310-rulefit/bin/python`.

### Exact Model Metrics To Include

| model | accuracy | precision_macro | recall_macro | f1_macro | auc |
| --- | --- | --- | --- | --- | --- |
| svis_statistical_only_decision_tree | 0.574713 | 0.423913 | 0.439032 | 0.428546 | 0.467097 |
| concept_only_decision_tree | 0.655172 | 0.527778 | 0.519355 | 0.513060 | 0.530968 |
| ss_virulex_fused_decision_tree | 0.632184 | 0.530303 | 0.527097 | 0.527174 | 0.524839 |
| svis_statistical_only_rulefit | 0.632184 | 0.530303 | 0.527097 | 0.527174 | 0.590323 |
| concept_only_rulefit | 0.666667 | 0.541585 | 0.527419 | 0.520798 | 0.583226 |
| ss_virulex_fused_rulefit | 0.689655 | 0.599034 | 0.579355 | 0.582993 | 0.593548 |

Best saved model:

- `ss_virulex_fused_rulefit`
- Accuracy: 0.689655.
- Macro F1: 0.582993.
- AUC: 0.593548.

### Figure Paths That May Be Referenced

- `outputs/ss_virulex_ddi/ddi_main/final_results/plots/metric_comparison_bar_chart.png`
- `outputs/ss_virulex_ddi/ddi_main/final_results/plots/confusion_matrix_heatmaps.png`
- `outputs/ss_virulex_ddi/ddi_main/final_results/plots/feature_importance_top15.png`
- `outputs/ss_virulex_ddi/ddi_main/final_results/plots/zfmis_ranking_top20.png`
- `outputs/ss_virulex_ddi/ddi_main/final_results/plots/concept_encoder_performance.png`
- `outputs/ss_virulex_ddi/ddi_main/visual_explanations/heatmaps/heatmap_cases_ddi.csv`

### Safe Claims

- SS-VIRULEX was tested end-to-end on the DDI dermatology dataset.
- The pipeline generated statistical features, concept scores, fused features, ZFMIS rankings, rules, predictions, metrics, confusion matrices, plots, and visual explanation overlays.
- The fused RuleFit model achieved the best saved macro F1 and accuracy in the current run.
- The fused models include both statistical and semantic concept features in their selected feature/rule representations.
- Visual explanations are model-derived attribution maps.

### Claims That Must Not Be Made

- Do not claim that the system provides clinical diagnoses.
- Do not claim that heatmaps are expert-validated lesion segmentations.
- Do not claim that completed lesion-mask-alignment metrics are available for `ddi_main`; they were not found in saved outputs.
- Do not claim external validation, cross-validation, statistical significance testing, calibration testing, or subgroup fairness testing.
- Do not claim that the official pretrained Med-MICN checkpoint was used.
- Do not claim that the original SVIS-RULEX notebooks were directly executed during the DDI run.

### Limitations To Acknowledge

- Single-dataset evaluation.
- Class imbalance.
- Low malignant recall.
- Weak or zero concept F1 for many rare concepts.
- No external validation.
- No cross-validation.
- No statistical significance testing.
- No calibration analysis.
- No subgroup/fairness analysis.
- No completed saved lesion-mask-alignment evaluation in the current run.
- Visual explanations are computational attribution maps, not clinical annotations.

