# SS-VIRULEX Run and Implementation Summary

Project root:

`/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main`

This document summarizes the current DDI-based SS-VIRULEX implementation as it exists in this workspace. It is a handover for understanding and re-running the latest successful DDI experiment.

## 1. Current Pipeline Structure

### 1. Dataset Loading and Metadata Preparation

What it does:

- Loads DDI dermatology metadata from the local Med-MICN dataset folder.
- Merges `ddi_metadata_concept.csv` with `image.csv` using `DDI_ID`.
- Drops rows marked `Do not consider this image`.
- Keeps only images that exist on disk.
- Creates a shared metadata table used by both the statistical and concept branches.
- Assigns a fixed 80/20 stratified train/test split with random seed 42.

Responsible code:

- `ss_virulex/run_ddi_experiment.py`
- `ss_virulex/ddi_experiment.py`
- `ss_virulex/ddi_dataset.py`

Main output:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/ddi_metadata.csv`

### 2. Statistical Branch

What it does:

- Reads the shared DDI metadata table.
- Loads each image and resizes it to 224 x 224.
- Uses MobileNetV2 with ImageNet weights as the deep image feature extractor.
- Computes the 26 canonical SVIS-RULEX statistical features from the extracted deep feature vector.
- Exports the statistical baseline table.

Important note:

- This is an SVIS-RULEX-style statistical branch implemented in the SS-VIRULEX helper module. It preserves the SVIS-RULEX statistical feature idea and feature names, but the DDI run does not execute the original SVIS-RULEX notebooks directly.

Responsible code:

- `ss_virulex/svis_export.py`
- `ss_virulex/schemas.py`

Main output:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/svis_rulex_baseline/ddi_statistical_features.csv`

The 26 statistical features are:

`stat_mean`, `stat_std`, `stat_variance`, `stat_median`, `stat_range`, `stat_skewness`, `stat_kurtosis`, `stat_entropy`, `stat_energy`, `stat_contrast`, `stat_mean_abs_dev`, `stat_min`, `stat_max`, `stat_iqr`, `stat_percentile_25`, `stat_percentile_50`, `stat_percentile_75`, `stat_snr`, `stat_cv`, `stat_autocorrelation`, `stat_shannon_entropy`, `stat_root_mean_square`, `stat_harmonic_mean`, `stat_geometric_mean`, `stat_std_error_mean`, `stat_median_abs_dev`.

### 3. Concept Semantic Branch

What it does:

- Uses real DDI/SkinCon concept annotations from `image.csv`.
- Exports the real binary concept labels into the SS-VIRULEX Med-MICN-style schema.
- Trains a supervised DDI concept encoder using MobileNetV2 image features as input and the real SkinCon/DDI concept labels as targets.
- Produces continuous concept probabilities for each image.
- Produces binary concept labels by thresholding the learned concept probabilities at 0.5.

Important note:

- The concept scores are not random, not proxy, and not label-leaked from benign/malignant class labels.
- The current local Med-MICN folder does not include an official saved Med-MICN checkpoint, so this is a Med-MICN-style supervised DDI concept encoder trained locally from the available real concept labels.

Responsible code:

- `ss_virulex/ddi_dataset.py`
- `ss_virulex/ddi_concept_training.py`
- `ss_virulex/config.py`

Main outputs:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_labels.csv`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_outputs.csv`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_model/ddi_concept_encoder.keras`

Concepts used:

`Vesicle`, `Papule`, `Exudate`, `Fissure`, `Xerosis`, `Warty/Papillomatous`, `Brown(Hyperpigmentation)`, `Translucent`, `White(Hypopigmentation)`, `Erythema`, `Wheal`, `Pigmented`, `Cyst`.

### 4. Feature Fusion

What it does:

- Joins the SVIS-style statistical output and learned concept output using `image_id`.
- Keeps image identity columns, true labels, all 26 statistical features, all continuous concept scores, all binary concept labels, and optional baseline prediction/heatmap placeholders.

Responsible code:

- `ss_virulex/fusion.py`
- `ss_virulex/ddi_experiment.py`

Main output:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/fused_features_ddi.csv`

### 5. Augmented ZFMIS

What it does:

- Runs zero-fraction filtering over the combined candidate feature pool.
- Candidate pool is statistical features plus continuous concept scores.
- Runs mutual information ranking.
- Selects the top features with readable feature names.
- Adds binary concept labels for any selected concept-score features so rules can use score and label forms.

Responsible code:

- `ss_virulex/zfmis.py`
- `ss_virulex/ddi_experiment.py`

Main outputs:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/selected_features_ddi.csv`

### 6. Rule-Based Modeling

What it does:

- Trains three Decision Tree settings:
  - SVIS statistical-only baseline.
  - Concept-only baseline.
  - Fused SS-VIRULEX model.
- Trains three RuleFit settings through a separate Python 3.10 environment using `imodels.RuleFitClassifier`.
- Uses the same train/test split for all settings.
- Saves metrics, predictions, feature importance, confusion matrices, and readable rules.

Responsible code:

- `ss_virulex/ddi_experiment.py`
- `ss_virulex/rule_models.py`
- `ss_virulex/run_rulefit_imodels.py`

Main outputs:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/dt_rules_ddi.txt`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/rulefit_rules_ddi.txt`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/metrics_ddi.csv`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/predictions_ddi.csv`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/feature_importance_ddi.csv`

### 7. Visual Explanation

What it does:

- Saves the original image for selected test cases.
- Generates an original/statistical SFMOV-style heatmap.
- Generates a concept-aware SS-VIRULEX heatmap.
- The current stronger visualization path uses concept-specific MobileNetV2 Grad-CAM salience from the trained DDI concept encoder, then fuses that salience with the SFMOV map.
- The heatmap manifest records the true label, prediction, top concept scores, salience method, output paths, and an applied Decision Tree rule.

Responsible code:

- `ss_virulex/ddi_experiment.py`
- `ss_virulex/concept_salience.py`
- `ss_virulex/visual_utils.py`
- `ss_virulex/run_ddi_spatial_heatmaps.py`

Main output:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/heatmaps_ddi/`

Important limitation:

- These are Grad-CAM-based concept salience overlays, not expert-drawn pixel-level dermatology concept masks.

### 8. Final Reports and Saved Outputs

What it does:

- Saves a markdown experiment report.
- Saves machine-readable safety checks.
- Saves all intermediate CSV files needed to audit the experiment.

Responsible code:

- `ss_virulex/ddi_experiment.py`

Main outputs:

- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/experiment_report_ddi.md`
- `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/safety_checks_ddi.json`

## 2. Exact Run Command Used

The latest successful full DDI experiment was run from the project root:

`/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main`

Command:

```bash
.venv/bin/python -m ss_virulex.run_ddi_experiment \
  --full-dataset \
  --zero-fraction-threshold 1.0 \
  --rulefit-python .venv310-rulefit/bin/python
```

Environment/interpreters:

- Main experiment: `.venv/bin/python`
- RuleFit subprocess: `.venv310-rulefit/bin/python`

Important flags:

- `--full-dataset`: used all available usable DDI rows, not the debug subset.
- `--zero-fraction-threshold 1.0`: kept candidate features even when many values were zero.
- `--rulefit-python .venv310-rulefit/bin/python`: enabled RuleFit through the Python 3.10 environment.

After the full run, the spatial concept-aware heatmaps can be regenerated without retraining by running:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_spatial_heatmaps
```

That heatmap refresh uses the saved fused table, selected features, predictions, and trained concept encoder.

## 3. Generated Outputs and Save Locations

| Output File / Folder | Full Save Path | What It Contains | Why It Matters |
|---|---|---|---|
| `ddi_metadata.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/ddi_metadata.csv` | 433 usable image rows with image IDs, image paths, class names, labels, DDI metadata, and train/test split. | Single source of truth for both branches. |
| `ddi_statistical_features.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/svis_rulex_baseline/ddi_statistical_features.csv` | Image identity columns plus 26 SVIS-style statistical features. | Statistical baseline and statistical half of fusion. |
| `ddi_concept_labels.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_labels.csv` | Real SkinCon/DDI binary concept labels exported into the Med-MICN-style schema. | Supervision target for the concept encoder. |
| `ddi_concept_outputs.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_outputs.csv` | Learned continuous concept scores and thresholded concept labels for 13 concepts. | Semantic branch output used by fusion, ZFMIS, rules, and heatmaps. |
| `ddi_concept_model/` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_model/` | Saved Keras concept encoder, scaler, MobileNet feature cache, training history, metrics, manifest. | Reuse and audit of learned concept branch. |
| `ddi_concept_training_metrics.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/med_micn_baseline/ddi_concept_training_metrics.csv` | Per-concept accuracy, precision, recall, F1, AUC. | Shows concept encoder quality and concept imbalance issues. |
| `fused_features_ddi.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/fused_features_ddi.csv` | Joined statistical and concept features for all 433 rows. | Main SS-VIRULEX feature table. |
| `zfmis_ranking_ddi.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv` | Zero fractions, mutual information scores, ranks, selected flags. | Evidence that ZFMIS ranked statistical and semantic features together. |
| `selected_features_ddi.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/selected_features_ddi.csv` | Identity columns, selected features, and selected concept labels. | Input to fused Decision Tree and RuleFit. |
| `dt_rules_ddi.txt` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/dt_rules_ddi.txt` | Readable Decision Tree rules for statistical-only, concept-only, and fused settings. | Thesis evidence for interpretable rule extraction. |
| `rulefit_rules_ddi.txt` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/rulefit_rules_ddi.txt` | Readable RuleFit linear terms and rules for all settings. | Second interpretable rule model. |
| `metrics_ddi.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/metrics_ddi.csv` | Accuracy, precision macro, recall macro, F1 macro, AUC, confusion matrix for six model settings. | Main results table. |
| `predictions_ddi.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/predictions_ddi.csv` | Test-set predictions and probabilities for DT and RuleFit settings. | Error analysis and heatmap case selection. |
| `feature_importance_ddi.csv` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/feature_importance_ddi.csv` | Decision Tree and RuleFit feature importance summaries. | Shows which statistical/concept features drive decisions. |
| `confusion_matrices_ddi/` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/confusion_matrices_ddi/` | One confusion matrix CSV per model setting. | Class-level error reporting. |
| `heatmaps_ddi/` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/heatmaps_ddi/` | Original images, SFMOV heatmaps, concept salience maps, concept-aware heatmaps, and `heatmap_cases_ddi.csv`. | Visual explanation output. |
| `safety_checks_ddi.json` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/safety_checks_ddi.json` | Flags confirming no proxy/random concepts, no class-label concept leakage, split and ID alignment. | Reproducibility and thesis safety check. |
| `experiment_report_ddi.md` | `/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/experiment_report_ddi.md` | Human-readable experiment summary, metrics table, top selected features, rules, concept metrics, limitations. | Open this first for thesis results. |

## 4. Current Experiment Results

Dataset:

- DDI dermatology images from `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images`.
- Usable rows: 433.
- Class distribution: 311 Benign, 122 Malignant.
- Train/test split: Benign 249 train / 62 test; Malignant 97 train / 25 test.
- Concepts: 13 DDI/SkinCon concepts.
- Full dataset was used. `quick_debug_subset` was false.

Concept score status:

- The concept scores are real learned probabilities from the supervised DDI concept encoder.
- They are not proxy values, random values, or generated from malignant/benign labels.

Metrics from `metrics_ddi.csv`:

| Model | Accuracy | Precision Macro | Recall Macro | F1 Macro | AUC |
|---|---:|---:|---:|---:|---:|
| SVIS statistical-only Decision Tree | 0.5747 | 0.4239 | 0.4390 | 0.4285 | 0.4671 |
| Concept-only Decision Tree | 0.6092 | 0.4989 | 0.4990 | 0.4976 | 0.5535 |
| SS-VIRULEX fused Decision Tree | 0.6552 | 0.5617 | 0.5552 | 0.5567 | 0.5842 |
| SVIS statistical-only RuleFit | 0.6322 | 0.5303 | 0.5271 | 0.5272 | 0.5903 |
| Concept-only RuleFit | 0.7011 | 0.5957 | 0.5516 | 0.5447 | 0.5903 |
| SS-VIRULEX fused RuleFit | 0.6897 | 0.5841 | 0.5555 | 0.5538 | 0.6581 |

Best-performing model by F1 macro:

- `ss_virulex_fused_decision_tree`, F1 macro `0.5567`.

Other important best scores:

- Best accuracy: `concept_only_rulefit`, accuracy `0.7011`.
- Best AUC: `ss_virulex_fused_rulefit`, AUC `0.6581`.

Key comparison:

- The fused SS-VIRULEX Decision Tree improves over the SVIS statistical-only Decision Tree on accuracy, precision macro, recall macro, F1 macro, and AUC.
- The fused SS-VIRULEX Decision Tree also improves over the concept-only Decision Tree on all reported metrics.
- The fused SS-VIRULEX RuleFit improves over SVIS statistical-only RuleFit in accuracy, precision macro, recall macro, F1 macro, and AUC.
- Concept-only RuleFit has the highest accuracy, but fused RuleFit has the highest AUC.

Top selected fused features:

| Rank | Feature | Feature Type | Mutual Information |
|---:|---|---|---:|
| 1 | `stat_mean` | statistical | 0.0539 |
| 2 | `stat_autocorrelation` | statistical | 0.0378 |
| 3 | `concept_White_Hypopigmentation_score` | concept score | 0.0344 |
| 4 | `stat_iqr` | statistical | 0.0339 |
| 5 | `concept_Warty_Papillomatous_score` | concept score | 0.0338 |
| 6 | `stat_max` | statistical | 0.0326 |
| 7 | `stat_range` | statistical | 0.0326 |
| 8 | `concept_Fissure_score` | concept score | 0.0314 |
| 9 | `concept_Brown_Hyperpigmentation_score` | concept score | 0.0292 |
| 10 | `stat_percentile_25` | statistical | 0.0288 |
| 11 | `stat_entropy` | statistical | 0.0251 |
| 12 | `stat_shannon_entropy` | statistical | 0.0251 |

Rules:

- The extracted fused Decision Tree and RuleFit rules do mix statistical terms and named concept features.
- Example fused Decision Tree terms include `stat_mean`, `stat_range`, `stat_iqr`, `concept_Fissure_score`, `concept_Brown_Hyperpigmentation_score`, and `concept_Warty_Papillomatous_score`.
- Example fused RuleFit terms include `stat_mean`, `stat_autocorrelation`, `concept_Warty_Papillomatous_score`, `concept_Brown_Hyperpigmentation_score`, and `concept_Fissure_score`.

## 5. Critical Things I Need to Know About the Current Implementation

1. Academically, the current model is best described as SS-VIRULEX using an SVIS-RULEX-style statistical branch plus a Med-MICN-style supervised DDI concept encoder trained from real SkinCon/DDI concept annotations.

2. The SVIS-RULEX-faithful part is the MobileNetV2/deep feature extraction, 26 statistical feature computation, ZFMIS-style filtering/ranking, rule extraction, and SFMOV-style visualization idea.

3. The Med-MICN-inspired part is the explicit dermatology concept vocabulary, concept-label supervision, learned concept scores, and concept-based semantic branch.

4. This is not an exact original Med-MICN checkpoint run. No official saved Med-MICN checkpoint is available locally, so the current branch trains a local Keras concept encoder from the available DDI/SkinCon concept labels.

5. The current experiment is DDI dermatology only.

6. Concept scores are real learned probabilities. They are generated by MobileNetV2 image features followed by a supervised multi-label concept probability head.

7. Label leakage is avoided for concept score generation: benign/malignant class labels are not used as concept targets.

8. Concept scores are passed into ZFMIS together with the statistical features. Binary concept labels are then added for selected concept-score features so the rule models can use readable semantic labels.

9. Final rules genuinely use both statistical and concept features. This is visible in `dt_rules_ddi.txt`, `rulefit_rules_ddi.txt`, and the report.

10. The current SFMOV implementation is an adapted visual explanation. It has original/statistical SFMOV-style heatmaps and concept-aware maps. The stronger path uses concept-specific Grad-CAM salience from the learned concept encoder, but it is not validated against expert pixel-level concept masks.

11. Practical limitations:
    - DDI is imbalanced: 311 Benign vs 122 Malignant.
    - Several concepts are rare, so some concept encoder metrics have high accuracy but zero recall/F1.
    - The concept encoder is local and supervised, not the original authors' Med-MICN checkpoint.
    - RuleFit requires the separate Python 3.10 environment.
    - Heatmaps are explanatory approximations and should not be presented as expert segmentations.

12. Improvements before final thesis experiments:
    - Repeat runs with cross-validation or multiple seeds.
    - Tune Decision Tree/RuleFit hyperparameters with nested validation.
    - Address class imbalance and rare concept imbalance.
    - If official Med-MICN weights become available, compare against the local concept encoder.
    - If expert pixel masks become available, evaluate concept salience spatially.

## 6. How to Re-Run This Project

### A. Required Folders and Files

Required DDI data folder:

`/Users/samehissa/NeurIPS24-Med_MICN/dataset/images`

Required DDI files:

- `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/ddi_metadata_concept.csv`
- `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/image.csv`
- DDI image files such as `000062.png`, `000084.png`, etc.

Required project folder:

`/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main`

### B. Environment Requirements

Main environment:

- `.venv`
- Python used by latest run: `.venv/bin/python`
- Needs TensorFlow/Keras, NumPy, pandas, scikit-learn, Pillow, matplotlib, scipy.

RuleFit environment:

- `.venv310-rulefit`
- Python used by RuleFit: `.venv310-rulefit/bin/python`
- Needs `imodels` and scikit-learn-compatible dependencies.

Activate the main environment:

```bash
source .venv/bin/activate
```

### C. Exact Command to Run

From the project root:

```bash
.venv/bin/python -m ss_virulex.run_ddi_experiment \
  --full-dataset \
  --zero-fraction-threshold 1.0 \
  --rulefit-python .venv310-rulefit/bin/python
```

Optional heatmap-only refresh after a run:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_spatial_heatmaps
```

### D. Outputs to Check After Completion

Check these first:

- `outputs/ss_virulex_fusion/experiment_report_ddi.md`
- `outputs/ss_virulex_fusion/metrics_ddi.csv`
- `outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv`
- `outputs/ss_virulex_fusion/selected_features_ddi.csv`
- `outputs/ss_virulex_fusion/dt_rules_ddi.txt`
- `outputs/ss_virulex_fusion/rulefit_rules_ddi.txt`
- `outputs/ss_virulex_fusion/heatmaps_ddi/heatmap_cases_ddi.csv`
- `outputs/ss_virulex_fusion/safety_checks_ddi.json`

### E. First Output File to Open

Open this first:

`/Users/samehissa/Downloads/XAI-Med-Images-Stat-Visual-Rules-main/outputs/ss_virulex_fusion/experiment_report_ddi.md`

It gives the fastest human-readable summary of the dataset, metrics, selected features, rules, concept encoder metrics, and limitations.
