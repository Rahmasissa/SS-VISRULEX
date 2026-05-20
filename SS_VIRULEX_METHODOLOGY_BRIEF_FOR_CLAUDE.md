# SS-VIRULEX Methodology Chapter Brief for Claude

Use this document as the source brief for generating the thesis methodology chapter. The methodology must describe the implementation that currently exists in this workspace, not an idealized version.

Project root:

`/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main`

Latest structured DDI experiment report:

`outputs/ss_virulex_ddi/<run_name>/final_results/summary_report.md`

The latest generated DDI run name is recorded in:

`outputs/ss_virulex_ddi/LATEST_RUN.txt`

In the current workspace, the full structured run is `ddi_main`; use `<run_name>` as a placeholder when writing reusable methodology text.

The old flat output folders (`outputs/ss_virulex_fusion/`, `outputs/svis_rulex_baseline/`, and `outputs/med_micn_baseline/`) are legacy locations from earlier runs. New DDI runs are self-contained under `outputs/ss_virulex_ddi/<run_name>/`. See `SS_VIRULEX_OUTPUT_LAYOUT.md` for the current output tree and old-path-to-new-path mapping.

## A. Recommended Methodology Chapter Outline

### 1. Chapter Introduction

Purpose:

- Introduce SS-VIRULEX: Semantic-Statistical Visual Interpretable Rule-based Explainer.
- Explain that SS-VIRULEX is a hybrid XAI framework combining statistical image descriptors, semantic concept learning, feature selection, rule extraction, and visual explanation.
- State that the implemented experiment uses the DDI dermatology dataset because it provides real SkinCon/DDI concept annotations.

Key points:

- The goal is interpretable medical image classification.
- The system provides three complementary explanations:
  - selected statistical and semantic features;
  - human-readable Decision Tree and RuleFit rules;
  - SFMOV-style and concept-aware heatmaps.

### 2. Overall SS-VIRULEX Framework

Describe the architecture in execution order:

1. Dataset loading and metadata creation.
2. Statistical branch based on SVIS-RULEX principles.
3. Semantic concept branch inspired by Med-MICN.
4. Fusion of statistical and concept features.
5. Augmented ZFMIS feature ranking and selection.
6. Rule-based modeling using Decision Tree and RuleFit.
7. Visual explanation using SFMOV and concept-aware Grad-CAM salience.
8. Evaluation and output generation.

Important wording:

- The current implementation is not a direct execution of the original SVIS-RULEX notebooks or an official pretrained Med-MICN checkpoint.
- It is an SS-VIRULEX integration that preserves the SVIS-RULEX statistical design and uses a Med-MICN-style supervised concept branch trained from real DDI/SkinCon concept labels.

### 3. Dataset and Experimental Setting

Dataset:

- DDI dermatology images from:
  `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images`

Source files:

- `ddi_metadata_concept.csv`
- `image.csv`

Dataset processing:

- Metadata and concept labels are merged using `DDI_ID`.
- Rows marked `Do not consider this image` are removed.
- Only images that exist on disk are retained.
- The final usable dataset contains 433 images.

Class distribution:

- Benign: 311 images.
- Malignant: 122 images.

Train/test split:

- Fixed random seed: 42.
- Stratified 80/20 split.
- Benign: 249 train, 62 test.
- Malignant: 97 train, 25 test.

### 4. Metadata Construction and Preprocessing

Responsible files:

- `ss_virulex/ddi_dataset.py`
- `ss_virulex/ddi_experiment.py`
- `ss_virulex/run_ddi_experiment.py`

Main output:

- `outputs/ss_virulex_ddi/<run_name>/dataset/ddi_metadata.csv`

Columns include:

- `image_id`
- `image_path`
- `class_name`
- `true_label`
- `label`
- `DDI_ID`
- `DDI_file`
- `disease`
- `skin_tone`
- `split`

Methodology wording:

> A single metadata table was created and used as the source of truth for both branches. This guarantees that the statistical and concept branches process the same images in the same order and use the same train/test split.

### 5. SVIS-RULEX Statistical Branch

Responsible files:

- `ss_virulex/svis_export.py`
- `ss_virulex/schemas.py`

Main output:

- `outputs/ss_virulex_ddi/<run_name>/statistical_branch/features/ddi_statistical_features.csv`

Process:

1. Each DDI image is loaded from `ddi_metadata.csv`.
2. Each image is resized to 224 x 224.
3. MobileNetV2 with ImageNet weights extracts deep image features using global average pooling.
4. A 26-dimensional statistical feature vector is computed from the extracted feature vector.

The 26 statistical features are:

- `stat_mean`
- `stat_std`
- `stat_variance`
- `stat_median`
- `stat_range`
- `stat_skewness`
- `stat_kurtosis`
- `stat_entropy`
- `stat_energy`
- `stat_contrast`
- `stat_mean_abs_dev`
- `stat_min`
- `stat_max`
- `stat_iqr`
- `stat_percentile_25`
- `stat_percentile_50`
- `stat_percentile_75`
- `stat_snr`
- `stat_cv`
- `stat_autocorrelation`
- `stat_shannon_entropy`
- `stat_root_mean_square`
- `stat_harmonic_mean`
- `stat_geometric_mean`
- `stat_std_error_mean`
- `stat_median_abs_dev`

Notation:

- Let image `I_i` be transformed into a deep feature vector `F_i`.
- The statistical branch maps `F_i` into `S_i in R^26`.

Important thesis-safe wording:

> The statistical branch follows the SVIS-RULEX statistical feature design by extracting MobileNetV2 image features and computing 26 statistical descriptors. In this implementation, the branch is modularized inside SS-VIRULEX helper code rather than executed through the original SVIS-RULEX notebooks.

### 6. Med-MICN-Style Concept Semantic Branch

Responsible files:

- `ss_virulex/ddi_dataset.py`
- `ss_virulex/ddi_concept_training.py`
- `ss_virulex/config.py`

Main outputs:

- `outputs/ss_virulex_ddi/<run_name>/concept_branch/labels/ddi_concept_labels.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/concept_scores/ddi_concept_outputs.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/metrics/ddi_concept_training_metrics.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/metrics/ddi_concept_encoder_metrics.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/metrics/training_history.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/embeddings/mobilenet_features.npy`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/ddi_concept_encoder.keras`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/feature_scaler.pkl`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/ddi_concept_encoder_manifest.json`

Concept vocabulary:

- Vesicle
- Papule
- Exudate
- Fissure
- Xerosis
- Warty/Papillomatous
- Brown(Hyperpigmentation)
- Translucent
- White(Hypopigmentation)
- Erythema
- Wheal
- Pigmented
- Cyst

Process:

1. Real SkinCon/DDI concept labels are exported from `image.csv`.
2. MobileNetV2 image features are extracted for each image.
3. Features are standardized using `StandardScaler`.
4. A supervised multi-label Keras concept encoder is trained using real concept annotations as targets.
5. The encoder outputs continuous concept probabilities.
6. Binary concept labels are generated by thresholding probabilities at 0.5.

Concept encoder structure:

- Input: MobileNetV2 pooled feature vector.
- Dense layer: 256 units, ReLU.
- Dropout: 0.25.
- Dense layer: 64 units, ReLU.
- Output layer: 13 sigmoid units, one per concept.
- Loss: binary cross-entropy.
- Optimizer: Adam.
- Early stopping on validation loss.

Notation:

- Let `C_i = [c_i1, c_i2, ..., c_i13]` be the continuous concept-score vector for image `I_i`.
- `c_ij in [0,1]` is the learned probability of concept `j`.

Important safety statement:

> The malignant/benign class labels are not used to generate concept scores. Concept supervision comes from real DDI/SkinCon binary concept annotations, avoiding class-label leakage in the concept branch.

Important thesis-safe wording:

> Because the local Med-MICN repository does not include an official pretrained Med-MICN checkpoint, this work implements a Med-MICN-style supervised concept branch trained from real DDI/SkinCon concept labels.

### 7. Feature Fusion

Responsible files:

- `ss_virulex/fusion.py`
- `ss_virulex/ddi_experiment.py`

Main output:

- `outputs/ss_virulex_ddi/<run_name>/fusion/fused_features_ddi.csv`

Process:

- The statistical table and concept-output table are joined using `image_id`.
- The fused table contains:
  - image identity columns;
  - true label;
  - 26 statistical features;
  - 13 continuous concept scores;
  - 13 binary concept labels;
  - split column.

Notation:

- Statistical vector: `S_i in R^26`.
- Concept-score vector: `C_i in R^13`.
- Fused SS-VIRULEX feature vector:

`X_i = [S_i || C_i]`

where `||` denotes concatenation.

### 8. Augmented ZFMIS Feature Selection

Responsible files:

- `ss_virulex/zfmis.py`
- `ss_virulex/ddi_experiment.py`

Main outputs:

- `outputs/ss_virulex_ddi/<run_name>/zfmis/zfmis_ranking_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/zfmis/selected_features_ddi.csv`

Candidate feature pool:

- 26 statistical features.
- 13 continuous concept scores.

Process:

1. Candidate features are passed through zero-fraction filtering.
2. Mutual information between each retained feature and the class label is computed.
3. Features are ranked by mutual information score.
4. Top-k features are selected.
5. Binary concept labels corresponding to selected concept-score features are added for rule readability.

Latest top selected features:

| Rank | Feature | Type | Mutual Information |
|---:|---|---|---:|
| 1 | `stat_mean` | statistical | 0.0539 |
| 2 | `concept_Translucent_score` | concept score | 0.0537 |
| 3 | `concept_Erythema_score` | concept score | 0.0405 |
| 4 | `stat_autocorrelation` | statistical | 0.0378 |
| 5 | `stat_iqr` | statistical | 0.0339 |
| 6 | `stat_max` | statistical | 0.0326 |
| 7 | `stat_range` | statistical | 0.0326 |
| 8 | `stat_percentile_25` | statistical | 0.0288 |
| 9 | `stat_entropy` | statistical | 0.0251 |
| 10 | `stat_shannon_entropy` | statistical | 0.0251 |
| 11 | `concept_Wheal_score` | concept score | 0.0231 |
| 12 | `stat_kurtosis` | statistical | 0.0214 |

Methodology emphasis:

> ZFMIS is augmented because it ranks both statistical descriptors and semantic concept scores in the same feature-selection pool.

### 9. Rule-Based Modeling

Responsible files:

- `ss_virulex/ddi_experiment.py`
- `ss_virulex/rule_models.py`
- `ss_virulex/run_rulefit_imodels.py`

Main outputs:

- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/generated_rules/rulefit_rules_ddi.txt`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/metrics/`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/predictions/`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/feature_importance/`
- `outputs/ss_virulex_ddi/<run_name>/final_results/evaluation_metrics/metrics_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/predictions/predictions_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/feature_importance/feature_importance_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/confusion_matrices/`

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

RuleFit implementation:

- Uses `imodels.RuleFitClassifier`.
- Runs through separate Python 3.10 environment:
  `.venv310-rulefit/bin/python`

Methodology emphasis:

> The fused SS-VIRULEX rule models are trained on selected combined features, allowing rules to contain both statistical thresholds and named concept terms.

Example fused Decision Tree rules from latest report:

- `IF concept_Erythema_score <= 0.2151 AND stat_iqr <= 0.7487 THEN 1`
- `IF concept_Erythema_score > 0.2151 AND concept_Wheal_score <= 0.0070 AND stat_mean <= 0.6103 THEN 0`

Example fused RuleFit rules from latest report:

- `IF stat_mean > 0.41282 and concept_Wheal_score <= 0.20287 and stat_iqr > 0.59601 and stat_max <= 4.88441 THEN class_score += -2.196565`
- `concept_Erythema_label: coef=2.302982, importance=0.802954`

### 10. Visual Explanation: SFMOV and Concept-Aware Heatmaps

Responsible files:

- `ss_virulex/ddi_experiment.py`
- `ss_virulex/concept_salience.py`
- `ss_virulex/visual_utils.py`
- `ss_virulex/run_ddi_spatial_heatmaps.py`

Main output folder:

- `outputs/ss_virulex_ddi/<run_name>/visual_explanations/heatmaps/`

Main heatmap manifest:

- `outputs/ss_virulex_ddi/<run_name>/visual_explanations/heatmaps/heatmap_cases_ddi.csv`

Visual outputs per selected image:

- Original image.
- Original/statistical SFMOV-style heatmap.
- Concept-aware SS-VIRULEX heatmap.
- Optional concept salience intermediate map.
- Top concept scores.
- Applied fused Decision Tree rule.

Current visual explanation method:

- The SFMOV-style heatmap is generated from image statistics.
- A concept-specific Grad-CAM salience map is generated from the trained DDI concept encoder.
- The final concept-aware heatmap combines the SFMOV map with the concept salience and concept score.

Important limitation:

> The heatmaps are model-derived visual explanations. They are not expert-validated pixel-level dermatology concept segmentations.

Recommended thesis wording:

> The final SS-VIRULEX visual explanation is the concept-aware heatmap, which integrates statistical SFMOV evidence with concept-specific Grad-CAM salience from the trained concept encoder.

Optional lesion-mask alignment extension:

- `ss_virulex/ddi_mask_alignment.py`
- `ss_virulex/run_ddi_mask_alignment.py`

This optional extension evaluates existing SS-VIRULEX attribution maps against externally supplied DDI-compatible lesion masks, such as sDDI/FEDD lesion masks. It does not add a segmentation branch and does not train a lesion segmentation model. It recomputes numeric SFMOV, concept Grad-CAM salience, and fused SS-VIRULEX concept-aware maps, then compares them with binary lesion masks using IoU, Dice, coverage, pointing-game hit, center-of-mass hit, salience mass inside the lesion, and pixel-level AUC.

Example command:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_mask_alignment \
  --run-name <run_name> \
  --mask-root /actual/path/to/FEDD/ddi_labels
```

Main outputs:

- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/per_image_mask_alignment_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/summary_mask_alignment_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/threshold_mask_alignment_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/missing_masks_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/mask_alignment_errors_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/mask_alignment_manifest.json`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/numeric_maps/`
- `outputs/ss_virulex_ddi/<run_name>/lesion_mask_alignment/overlays/`

Thesis-safe wording if this extension is used:

> A lesion-mask-alignment evaluation was added for cases where external DDI-compatible lesion masks are available. This analysis measures whether model-derived SS-VIRULEX attribution maps spatially overlap annotated lesion regions. The resulting scores provide a clinically grounded evaluation of attribution localization, but they do not convert the heatmaps into expert-validated concept segmentations or clinical diagnoses.

### 11. Evaluation Protocol

Responsible outputs:

- `outputs/ss_virulex_ddi/<run_name>/final_results/evaluation_metrics/metrics_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/predictions/predictions_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/confusion_matrices/`
- `outputs/ss_virulex_ddi/<run_name>/final_results/plots/metric_comparison_bar_chart.png`
- `outputs/ss_virulex_ddi/<run_name>/final_results/plots/confusion_matrix_heatmaps.png`
- `outputs/ss_virulex_ddi/<run_name>/final_results/plots/feature_importance_top15.png`
- `outputs/ss_virulex_ddi/<run_name>/final_results/plots/zfmis_ranking_top20.png`
- `outputs/ss_virulex_ddi/<run_name>/final_results/plots/concept_encoder_performance.png`

Metrics:

- Accuracy.
- Precision macro.
- Recall macro.
- F1 macro.
- AUC.
- Confusion matrix.

Rationale:

- Macro metrics are important because the dataset is imbalanced.
- AUC is reported when probability scores are available.

Latest metrics:

| Model | Accuracy | Precision Macro | Recall Macro | F1 Macro | AUC |
|---|---:|---:|---:|---:|---:|
| SVIS statistical-only Decision Tree | 0.5747 | 0.4239 | 0.4390 | 0.4285 | 0.4671 |
| Concept-only Decision Tree | 0.6667 | 0.5267 | 0.5155 | 0.5023 | 0.5190 |
| SS-VIRULEX fused Decision Tree | 0.6207 | 0.5317 | 0.5310 | 0.5313 | 0.5484 |
| SVIS statistical-only RuleFit | 0.6322 | 0.5303 | 0.5271 | 0.5272 | 0.5903 |
| Concept-only RuleFit | 0.5977 | 0.4139 | 0.4432 | 0.4217 | 0.5529 |
| SS-VIRULEX fused RuleFit | 0.6437 | 0.5154 | 0.5113 | 0.5054 | 0.6703 |

Best model by F1 macro:

- `ss_virulex_fused_decision_tree`
- F1 macro: `0.5313`

Best AUC:

- `ss_virulex_fused_rulefit`
- AUC: `0.6703`

Interpretation:

- SS-VIRULEX fused Decision Tree gives the best F1 macro.
- SS-VIRULEX fused RuleFit gives the best AUC.
- The concept-only Decision Tree gives higher accuracy than fused Decision Tree, but lower F1 macro than fused Decision Tree.
- The fused models are strongest when evaluated using interpretability-centered and imbalance-sensitive criteria.

### 12. Safety and Reproducibility Checks

Responsible output:

- `outputs/ss_virulex_ddi/<run_name>/final_results/safety_checks_ddi.json`

Checks performed:

- No proxy concept scores.
- No random concept scores.
- Concept scores generated by supervised DDI concept encoder trained on real SkinCon labels.
- Class labels are not used to generate concept scores.
- Train/test split is stratified.
- Metadata and fused table have matching image counts.
- Image IDs are aligned across branches.

Run command:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_experiment \
  --run-name <run_name> \
  --full-dataset \
  --rulefit-python .venv310-rulefit/bin/python
```

Optional heatmap refresh:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_spatial_heatmaps \
  --run-name <run_name>
```

### 13. Limitations

Must include these limitations:

1. The current experiment uses DDI dermatology images.
2. The local Med-MICN repository does not provide an official pretrained Med-MICN checkpoint.
3. Therefore, the concept branch is a locally trained Med-MICN-style supervised concept encoder.
4. Several concept labels are rare, causing some concept encoder metrics to show high accuracy but low recall/F1.
5. DDI is class-imbalanced, with more benign than malignant images.
6. Concept-aware heatmaps are based on Grad-CAM salience, not expert pixel-level masks.
7. The original SVIS-RULEX notebooks are preserved as baseline references, but the DDI run uses modular SS-VIRULEX helper code.

## B. Report for Claude to Generate the Methodology Chapter

Give Claude the following instruction:

> Write a thesis methodology chapter for SS-VIRULEX using the implementation details below. The writing must be academically honest. Do not claim that the official Med-MICN checkpoint was used. Do not claim that the original SVIS-RULEX notebooks were directly executed. Describe the actual implementation: an SS-VIRULEX integration using an SVIS-RULEX-style statistical branch and a Med-MICN-style supervised DDI concept encoder trained from real DDI/SkinCon concept labels.

### Framework Name

SS-VIRULEX: Semantic-Statistical Visual Interpretable Rule-based Explainer.

### Methodological Aim

SS-VIRULEX aims to improve interpretability in medical image classification by combining:

- statistical rigor from SVIS-RULEX;
- semantic grounding from Med-MICN-style concept learning;
- feature ranking through augmented ZFMIS;
- human-readable rules through Decision Tree and RuleFit;
- visual explanation through statistical SFMOV and concept-aware heatmaps.

### Current Dataset

The implemented experiment uses the DDI dermatology dataset from the local Med-MICN workspace:

`/Users/samehissa/NeurIPS24-Med_MICN/dataset/images`

The two source files are:

- `ddi_metadata_concept.csv`
- `image.csv`

Final usable dataset:

- 433 images.
- Benign: 311.
- Malignant: 122.
- Dropped `Do not consider this image` rows: 43.
- Split: 80/20 stratified, random seed 42.
- Benign: 249 train, 62 test.
- Malignant: 97 train, 25 test.

### Implementation Flow

1. Build DDI metadata using `ss_virulex/ddi_dataset.py`.
2. Extract MobileNetV2 image features and compute 26 statistics using `ss_virulex/svis_export.py`.
3. Export real DDI/SkinCon concept labels.
4. Train a supervised DDI concept encoder using `ss_virulex/ddi_concept_training.py`.
5. Save continuous concept scores and binary labels.
6. Fuse statistical and concept outputs using `ss_virulex/fusion.py`.
7. Run augmented ZFMIS using `ss_virulex/zfmis.py`.
8. Train Decision Tree and RuleFit models using `ss_virulex/ddi_experiment.py` and `ss_virulex/run_rulefit_imodels.py`.
9. Generate rules, metrics, predictions, confusion matrices, feature importance, and heatmaps.
10. Generate final report and safety checks.

### Mathematical Formulation

Use this formulation in the chapter:

- Let `I_i` be the input medical image.
- A MobileNetV2 feature extractor maps `I_i` to a deep feature vector `F_i`.
- The statistical branch computes:

`S_i = phi_stat(F_i), S_i in R^26`

- The concept branch computes:

`C_i = phi_concept(F_i), C_i in [0,1]^13`

- The fused SS-VIRULEX representation is:

`X_i = [S_i || C_i]`

- Augmented ZFMIS ranks features in `X_i` using zero filtering and mutual information:

`MI(x_j, y)`

- The selected feature vector is:

`X_i* = select_top_k(X_i)`

- Rule-based models learn interpretable functions:

`y_hat_i = g_rule(X_i*)`

where `g_rule` is either a Decision Tree or RuleFit model.

### Important Output Files

Metadata:

- `outputs/ss_virulex_ddi/<run_name>/dataset/ddi_metadata.csv`
- `outputs/ss_virulex_ddi/<run_name>/dataset/dataset_summary.json`
- `outputs/ss_virulex_ddi/<run_name>/dataset/class_counts.json`
- `outputs/ss_virulex_ddi/<run_name>/dataset/split_counts.json`
- `outputs/ss_virulex_ddi/<run_name>/dataset/dropped_rows_summary.json`

Statistical branch:

- `outputs/ss_virulex_ddi/<run_name>/statistical_branch/features/ddi_statistical_features.csv`

Concept branch:

- `outputs/ss_virulex_ddi/<run_name>/concept_branch/labels/ddi_concept_labels.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/concept_scores/ddi_concept_outputs.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/embeddings/mobilenet_features.npy`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/ddi_concept_encoder.keras`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/feature_scaler.pkl`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/model/ddi_concept_encoder_manifest.json`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/metrics/ddi_concept_encoder_metrics.csv`
- `outputs/ss_virulex_ddi/<run_name>/concept_branch/metrics/ddi_concept_training_metrics.csv`

Fusion and selection:

- `outputs/ss_virulex_ddi/<run_name>/fusion/fused_features_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/zfmis/zfmis_ranking_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/zfmis/selected_features_ddi.csv`

Rules and metrics:

- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/generated_rules/decision_tree_rules_ddi.txt`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/generated_rules/rulefit_rules_ddi.txt`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/inputs/`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/metrics/`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/predictions/`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/feature_importance/`
- `outputs/ss_virulex_ddi/<run_name>/rule_based_modeling/logs/`
- `outputs/ss_virulex_ddi/<run_name>/final_results/evaluation_metrics/metrics_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/predictions/predictions_ddi.csv`
- `outputs/ss_virulex_ddi/<run_name>/final_results/confusion_matrices/`
- `outputs/ss_virulex_ddi/<run_name>/final_results/plots/`

Visual explanation:

- `outputs/ss_virulex_ddi/<run_name>/visual_explanations/heatmaps/`
- `outputs/ss_virulex_ddi/<run_name>/visual_explanations/heatmaps/heatmap_cases_ddi.csv`

Report:

- `outputs/ss_virulex_ddi/<run_name>/final_results/summary_report.md`
- `outputs/ss_virulex_ddi/<run_name>/final_results/safety_checks_ddi.json`
- `outputs/ss_virulex_ddi/<run_name>/config/run_config.json`
- `outputs/ss_virulex_ddi/<run_name>/config/arguments.txt`
- `outputs/ss_virulex_ddi/<run_name>/config/output_path_mapping.csv`
- `outputs/ss_virulex_ddi/<run_name>/logs/run.log`

### Results to Mention in Methodology or Experimental Setup

Metrics are usually more appropriate for the results chapter, but the methodology chapter may briefly state the evaluation protocol and model settings. If mentioning current experimental results, use:

- Best F1 macro: `ss_virulex_fused_decision_tree`, F1 macro `0.5313`.
- Best AUC: `ss_virulex_fused_rulefit`, AUC `0.6703`.

### Core Claim to Use

Use this sentence:

> SS-VIRULEX is implemented as an additive hybrid framework in which an SVIS-RULEX-style statistical feature branch and a Med-MICN-style supervised concept branch produce complementary feature spaces. These are fused before augmented ZFMIS selection, enabling the final rule-based models to express decisions using both measurable statistical thresholds and named semantic concepts.

### What Not to Claim

Do not claim:

- That this is an exact reproduction of the original Med-MICN model.
- That official Med-MICN checkpoints were used.
- That the concept-aware heatmaps are expert-validated segmentations.
- That the experiment uses a retired lung-imaging branch.
- That the original SVIS-RULEX notebooks were directly executed during the DDI run.

### Recommended Thesis-Safe Wording

Use this wording:

> The current implementation follows the design principles of SVIS-RULEX and Med-MICN while adapting them into a modular SS-VIRULEX framework. The statistical branch preserves the SVIS-RULEX idea of computing 26 statistical descriptors from deep image features. The semantic branch follows the Med-MICN concept-based interpretability principle by learning concept probabilities from real DDI/SkinCon annotations. Due to the absence of an official pretrained Med-MICN checkpoint in the local repository, a supervised DDI concept encoder was trained locally and used to generate real, non-random concept scores.

### Suggested Chapter Section Titles

1. Introduction to the Proposed Methodology.
2. SS-VIRULEX Framework Overview.
3. Dataset Preparation and Shared Metadata Construction.
4. Statistical Branch Based on SVIS-RULEX.
5. Semantic Concept Branch Inspired by Med-MICN.
6. Statistical-Semantic Feature Fusion.
7. Augmented ZFMIS Feature Selection.
8. Rule-Based Classification and Explanation.
9. Concept-Aware Visual Explanation.
10. Experimental Protocol and Evaluation Metrics.
11. Implementation Details and Reproducibility.
12. Methodological Limitations.
