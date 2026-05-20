# SS-VIRULEX Current Implementation Map

This document audits the current DDI SS-VIRULEX implementation against the uploaded
SS-VIRULEX architecture diagram. It is based on the code currently present in this
workspace and the latest generated DDI outputs under `outputs/`.

## 1. Current Pipeline Summary

The current trained model is a DDI dermatology version of SS-VIRULEX. It combines:

- an SVIS-RULEX-style statistical branch that extracts MobileNetV2 image features and computes 26 statistical features;
- a Med-MICN-style concept branch that uses real DDI/SkinCon concept labels to train a supervised concept encoder and export continuous concept probabilities;
- an SS-VIRULEX fusion layer that joins both branches by `image_id`;
- augmented ZFMIS that ranks the combined feature pool `[26 statistical features + concept score features]`;
- Decision Tree and RuleFit models trained under three settings: statistical-only, concept-only, and fused SS-VIRULEX;
- SFMOV-style baseline heatmaps and concept-aware heatmaps augmented by concept-specific MobileNetV2 Grad-CAM salience maps from the trained DDI concept encoder.

The current DDI implementation is not an exact execution of the original Med-MICN authors' pretrained model. The local Med-MICN repository does not ship a trained checkpoint. Instead, SS-VIRULEX trains an additive Med-MICN-style concept encoder from real DDI/SkinCon concept annotations.

## 2. Pipeline Match Verdict

Current trained DDI SS-VIRULEX implementation: **matches the uploaded pipeline with specific limitations**.

It implements the two-branch statistical + concept architecture, fused ZFMIS, readable rule extraction, and concept-aware heatmap generation. The main deviations are:

- the Med-MICN concept branch is adapted as a supervised DDI concept encoder rather than the original pretrained Med-MICN checkpoint;
- optional neural-symbolic Med-MICN reasoning is not active in the current DDI run;
- the DDI heatmap implementation now uses model-derived spatial concept Grad-CAM salience, but it is still not a manually annotated pixel-level concept segmentation;
- original SVIS notebooks are preserved as references, but the DDI run uses new Python integration modules rather than executing the notebooks directly.

## 3. Pipeline Alignment Table

| Pipeline Stage in Uploaded Diagram | What the Diagram Says Should Happen | What the Current DDI Code Actually Does | Status | Evidence |
|---|---|---|---|---|
| 1. Input & Pre-processing | Load medical images, preprocess to model input size. | Loads DDI dermatology PNG images, builds metadata, drops rows marked `Do not consider this image`, assigns stratified train/test split, resizes images to 224x224 for MobileNetV2 paths. | Fully Matches for DDI | `ss_virulex/ddi_dataset.py::prepare_ddi_dataset`, `_assign_split`; output `outputs/ss_virulex_fusion/ddi_metadata.csv` has 433 rows. |
| 2. Deep Feature Extraction | Use MobileNetV2/shared deep image features. | SVIS statistical branch uses MobileNetV2 ImageNet features. Concept branch also extracts MobileNetV2 ImageNet features for concept encoder training. They use the same images and architecture, but not one single shared tensor object through a unified graph. | Partially Matches | `ss_virulex/svis_export.py::export_svis_from_image_metadata`, `_build_feature_model`; `ss_virulex/ddi_concept_training.py::_extract_or_load_features`. |
| 3a. Statistical Feature Engineering | Compute 26 statistical features. | Computes exactly 26 canonical `stat_*` features from MobileNetV2 feature vectors. | Fully Matches | `ss_virulex/schemas.py::STAT_FEATURES_26`; `ss_virulex/svis_export.py::_compute_statistical_features`; output `outputs/svis_rulex_baseline/ddi_statistical_features.csv` has 26 `stat_*` columns. |
| 3b. Concept Vocabulary | Use named clinical/semantic concepts. | Uses 13 DDI/SkinCon dermatology concepts: Vesicle, Papule, Exudate, Fissure, Xerosis, Warty/Papillomatous, Brown(Hyperpigmentation), Translucent, White(Hypopigmentation), Erythema, Wheal, Pigmented, Cyst. | Fully Matches for DDI | `ss_virulex/config.py::DEFAULT_DERMATOLOGY_CONCEPTS`; output concept CSVs contain 13 concept score/label pairs. |
| 3b. Concept Labels / Supervision | Use concept labels or concept supervision. | Exports real SkinCon/DDI binary concept labels from `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/image.csv`. | Fully Matches | `ss_virulex/ddi_dataset.py::export_ddi_concept_outputs`; output `outputs/med_micn_baseline/ddi_concept_labels.csv`. |
| 3b. Learned Concept Scores | Produce continuous concept scores from images. | Trains a supervised Keras concept encoder on MobileNetV2 image features and real concept labels; writes continuous sigmoid probabilities and thresholded labels. | Fully Matches as an adapted Med-MICN-style branch | `ss_virulex/ddi_concept_training.py::train_ddi_concept_encoder`, `_build_concept_model`, `_build_concept_output`; output `outputs/med_micn_baseline/ddi_concept_outputs.csv`; manifest says `random_or_proxy_scores: false`. |
| 3b. Optional Neural-Symbolic Reasoning | Optional Med-MICN neural-symbolic concept reasoning. | Original Med-MICN repo contains neural reasoning code, but current DDI SS-VIRULEX run does not invoke it. `neural_symbolic_rule` output column exists but is empty. | Not Implemented in current DDI run | Original code: `/Users/samehissa/NeurIPS24-Med_MICN/train_skin_neural.py`, `models.py`; current outputs `ddi_concept_outputs.csv` have empty `neural_symbolic_rule`. |
| 4. Augmented ZFMIS | Receive statistical features + continuous concept scores, apply zero filtering and MI ranking. | Candidate features are `STAT_FEATURES_26 + concept_score_columns`. Zero-fraction filtering and `mutual_info_classif` are applied. | Fully Matches | `ss_virulex/zfmis.py::candidate_feature_columns`, `run_augmented_zfmis`; output `outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv`. |
| 4. Selected Feature Set | Selected features keep readable names. | Selected output keeps readable `stat_*` and `concept_<name>_score` names; selected concept labels are appended for selected concept scores. | Fully Matches | `ss_virulex/ddi_experiment.py::_add_selected_concept_labels`; output `outputs/ss_virulex_fusion/selected_features_ddi.csv`. |
| 5. Rule-Based Modeling | Train Decision Tree and RuleFit on selected combined features. | Trains three model settings: statistical-only, concept-only, and fused SS-VIRULEX. Fused setting uses selected statistical + concept score features plus matching concept label columns. | Fully Matches | `ss_virulex/ddi_experiment.py::_train_ddi_model_comparison`; outputs `dt_rules_ddi.txt`, `rulefit_rules_ddi.txt`, `metrics_ddi.csv`. |
| 5. Human-Readable Rules | Rules should include statistical thresholds and named concept features. | Fused rules include mixed conditions such as `stat_mean`, `stat_iqr`, `concept_Fissure_score`, `concept_Brown_Hyperpigmentation_score`, and `concept_Warty_Papillomatous_score`. | Fully Matches | `outputs/ss_virulex_fusion/dt_rules_ddi.txt`, `outputs/ss_virulex_fusion/rulefit_rules_ddi.txt`. |
| 6. Baseline SFMOV | Keep original SFMOV-style heatmap output. | Generates baseline SFMOV-style overlays from local mean, skewness, and entropy maps. | Partially Matches | `ss_virulex/ddi_experiment.py::_generate_ddi_heatmaps`; helper `ss_virulex/visual_utils.py::_image_stat_sfmov`; output `*_sfmov_original.png`. |
| 6. Concept-Aware SFMOV | Use concept scores/salience to augment SFMOV, showing where and what concept supports the region. | Uses the top learned concept, computes a concept-specific Grad-CAM salience map from the trained DDI concept encoder, saves that salience map, and fuses it with the SFMOV map. It still does not use manual pixel-level concept segmentation. | Mostly Matches | `ss_virulex/concept_salience.py::ConceptGradCAMSalience`; `ss_virulex/ddi_experiment.py::_generate_ddi_heatmaps`; output `*_concept_salience.png`, `*_ss_virulex_concept_aware.png`, and `heatmap_cases_ddi.csv`. |
| Output Integration | Concept branch output feeds ZFMIS, rules, and SFMOV. | Concept scores feed ZFMIS, selected concept features feed Decision Tree/RuleFit, and top concept scores select the concept-specific Grad-CAM salience map used in SFMOV. | Fully Matches with Grad-CAM salience approximation | `zfmis_ranking_ddi.csv`, `selected_features_ddi.csv`, `dt_rules_ddi.txt`, `rulefit_rules_ddi.txt`, `heatmaps_ddi/heatmap_cases_ddi.csv`. |

## 4. Answers to Specific Verification Questions

- **A. Two-branch SS-VIRULEX?** Yes. Statistical branch: `svis_export.py`; concept branch: `ddi_dataset.py` + `ddi_concept_training.py`.
- **B. 26 statistical features?** Yes. `ddi_statistical_features.csv` has 26 `stat_*` features defined by `STAT_FEATURES_26`.
- **C. Real learned concept probabilities?** Yes. `ddi_concept_outputs.csv` is produced by a trained supervised concept encoder; safety checks and manifest mark proxy/random scores as false.
- **D. Concept scores passed into ZFMIS?** Yes. `zfmis.py::candidate_feature_columns` combines statistical columns and `concept_score_columns`.
- **E. Concept features selected?** Yes. Current `selected_features_ddi.csv` includes selected concept scores: `concept_White_Hypopigmentation_score`, `concept_Warty_Papillomatous_score`, `concept_Fissure_score`, and `concept_Brown_Hyperpigmentation_score`.
- **F. DT and RuleFit trained on fused statistical + concept features?** Yes for the `ss_virulex_fused_*` settings.
- **G. Rules combine statistical and concept terms?** Yes. Current fused DT and RuleFit files include mixed conditions over `stat_*` and named `concept_*_score` features.
- **H. SFMOV exactness?** Improved. It is now an SFMOV-style image-statistical heatmap plus concept-specific MobileNetV2 Grad-CAM salience from the trained concept encoder. It is still not manual pixel-level concept segmentation.
- **I. Neural-symbolic Med-MICN?** Not active. Original Med-MICN has code for `ConceptReasoningLayer`, but the current DDI SS-VIRULEX run does not call it.
- **J. Exact diagram match?** It matches the main additive SS-VIRULEX structure, but the thesis should describe the DDI concept branch and heatmap as adapted implementations.

## 5. As-Built SS-VIRULEX Project Map

| File / Folder | Origin | Used in Current DDI Run? | Pipeline Stage | Function / Aim |
|---|---|---:|---|---|
| `Custom mobilenetv2 complete code.ipynb` | Original SVIS-RULEX | Reference only | Deep feature extraction | Original notebook-style MobileNetV2 implementation. |
| `Statistical features extraction and Feature selection using ZFMIS.ipynb` | Original SVIS-RULEX | Reference only | Statistical features, ZFMIS | Original notebook for statistical features and ZFMIS-style feature selection. |
| `Rule-extraction-code.ipynb` | Original SVIS-RULEX | Reference only | Rule extraction | Original Decision Tree rule extraction notebook. |
| `RulefitGridsearchcode.ipynb` | Original SVIS-RULEX | Reference only | RuleFit | Original RuleFit/grid search reference. |
| `SFMOV heatmaps.ipynb` | Original SVIS-RULEX | Reference only | SFMOV | Original heatmap notebook reference. |
| `SS-VIRULEX Integrated Framework.ipynb` | New SS-VIRULEX | Not active in DDI CLI run | Notebook wrapper/reference | Notebook-style integrated framework, but the last DDI run used the command-line runner. |
| `/Users/samehissa/NeurIPS24-Med_MICN/models.py` | Original Med-MICN | Reference only | Med-MICN model definitions | Defines Med-MICN-style models returning features, task predictions, concept embeddings, and concept predictions. |
| `/Users/samehissa/NeurIPS24-Med_MICN/train_skin_neural.py` | Original Med-MICN | Reference only | Neural-symbolic reasoning | Contains `ConceptReasoningLayer` training/explanation code, not invoked in current DDI run. |
| `/Users/samehissa/NeurIPS24-Med_MICN/train_skin_black.py` | Original Med-MICN | Reference only | Black-box baseline | Training script reference, not used by current DDI SS-VIRULEX command. |
| `/Users/samehissa/NeurIPS24-Med_MICN/dataset/ddi_concept_dataset.py` | Original Med-MICN | Reference only | DDI dataset handling | Dataset class reference for DDI concepts. |
| `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/` | Original Med-MICN data | Yes | Input data | DDI image folder used by current run. |
| `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/ddi_metadata_concept.csv` | Original Med-MICN data | Yes | Metadata | DDI metadata source containing image IDs, disease, malignancy labels, skin tone, etc. |
| `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/image.csv` | Original Med-MICN data | Yes | Concept labels | Real SkinCon/DDI concept annotation table. |
| `ss_virulex/config.py` | New SS-VIRULEX | Yes | Configuration | Defines output layout and default DDI concept vocabulary. |
| `ss_virulex/schemas.py` | New SS-VIRULEX | Yes | Schema | Defines base columns, 26 statistical features, and concept column naming helpers. |
| `ss_virulex/run_ddi_experiment.py` | New SS-VIRULEX | Yes | Entry point | CLI entry point for current DDI run. |
| `ss_virulex/ddi_experiment.py` | New SS-VIRULEX | Yes | Orchestration | Main DDI pipeline: metadata, SVIS export, concept training, fusion, ZFMIS, rules, heatmaps, report. |
| `ss_virulex/ddi_dataset.py` | New SS-VIRULEX | Yes | Dataset and concept label export | Builds DDI metadata and exports real concept labels from SkinCon/DDI CSV. |
| `ss_virulex/ddi_concept_training.py` | New SS-VIRULEX | Yes | Concept branch | Trains supervised DDI concept encoder and writes learned concept probabilities. |
| `ss_virulex/svis_export.py` | New SS-VIRULEX | Yes | Statistical branch | Extracts MobileNetV2 features and computes 26 statistical features. |
| `ss_virulex/fusion.py` | New SS-VIRULEX | Yes | Fusion | Joins SVIS and concept outputs by `image_id`. |
| `ss_virulex/zfmis.py` | New SS-VIRULEX | Yes | Augmented ZFMIS | Zero filtering + mutual information ranking over stats + concept scores. |
| `ss_virulex/concept_salience.py` | New SS-VIRULEX | Yes | Spatial concept SFMOV | Computes concept-specific Grad-CAM maps from the trained DDI concept encoder for stronger spatial concept salience. |
| `ss_virulex/run_rulefit_imodels.py` | New SS-VIRULEX | Yes | RuleFit | Runs RuleFit through `imodels` in Python 3.10 environment. |
| `ss_virulex/rule_models.py` | New SS-VIRULEX | Partly/reference | Rule utilities | Provides reusable rule extraction helpers; DDI run uses `decision_tree_rules`. |
| `ss_virulex/visual_utils.py` | New SS-VIRULEX | Yes | Heatmap helpers | DDI run imports `_image_stat_sfmov`, `_concept_aware_map`, `_top_concepts`, `_save_overlay`. |
| `ss_virulex/run_ddi_spatial_heatmaps.py` | New SS-VIRULEX | Yes, heatmap refresh only | Spatial concept SFMOV | Regenerates DDI heatmaps from existing outputs and saved concept encoder without retraining the full experiment. |
| `ss_virulex/sfmov.py` | New SS-VIRULEX | Not active in DDI CLI run | Generic SFMOV | More general concept-aware SFMOV utility; DDI runner currently uses `visual_utils.py` helpers. |
| `.venv/` | Environment | Yes | Python 3.12 runtime | Main environment for DDI runner, TensorFlow/Keras, sklearn, pandas, etc. |
| `.venv310-rulefit/` | Environment | Yes | RuleFit runtime | Python 3.10 environment for `imodels.RuleFitClassifier`. |

## 6. Main Execution Flow

Command used for the full DDI run:

```bash
MPLCONFIGDIR=/private/tmp/mplconfig .venv/bin/python -m ss_virulex.run_ddi_experiment \
  --full-dataset \
  --zero-fraction-threshold 1.0 \
  --rulefit-python .venv310-rulefit/bin/python
```

Execution order:

1. **Entry point and configuration**
   - File: `ss_virulex/run_ddi_experiment.py`
   - Function: `main()`
   - Sets DDI defaults, full dataset mode, `test_fraction=0.2`, `random_seed=42`, `top_k=12`, MobileNetV2 ImageNet weights, RuleFit Python path.

2. **Dataset files are loaded**
   - File: `ss_virulex/ddi_dataset.py`
   - Functions: `prepare_ddi_dataset`, `_load_ddi_sources`
   - Source files: `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/ddi_metadata_concept.csv`, `/Users/samehissa/NeurIPS24-Med_MICN/dataset/images/image.csv`.

3. **Metadata is generated**
   - File: `ss_virulex/ddi_dataset.py`
   - Functions: `_build_metadata`, `_assign_split`
   - Output: `outputs/ss_virulex_fusion/ddi_metadata.csv`
   - Result: 433 usable rows, stratified train/test split.

4. **SVIS statistical features are generated**
   - File: `ss_virulex/svis_export.py`
   - Function: `export_svis_from_image_metadata`
   - Uses MobileNetV2 feature vectors and computes 26 statistical features.
   - Output: `outputs/svis_rulex_baseline/ddi_statistical_features.csv`.

5. **DDI concept labels are loaded/exported**
   - File: `ss_virulex/ddi_dataset.py`
   - Function: `export_ddi_concept_outputs`
   - Reads real SkinCon/DDI binary concept annotations.
   - Output: `outputs/med_micn_baseline/ddi_concept_labels.csv`.

6. **Concept encoder is trained**
   - File: `ss_virulex/ddi_concept_training.py`
   - Function: `train_ddi_concept_encoder`
   - Uses MobileNetV2 features as input and real concept labels as targets.
   - Outputs model and training artifacts in `outputs/med_micn_baseline/ddi_concept_model/`.

7. **Concept scores are produced**
   - File: `ss_virulex/ddi_concept_training.py`
   - Functions: `model.predict`, `_build_concept_output`
   - Output: `outputs/med_micn_baseline/ddi_concept_outputs.csv`
   - Contains continuous concept probabilities and thresholded predicted concept labels.

8. **Fused features are constructed**
   - File: `ss_virulex/fusion.py`
   - Function: `fuse_baseline_outputs`
   - Joins SVIS and concept outputs by `image_id`.
   - Output: `outputs/ss_virulex_fusion/fused_features_ddi.csv`.

9. **Augmented ZFMIS is run**
   - File: `ss_virulex/zfmis.py`
   - Function: `run_augmented_zfmis`
   - Applies zero filtering and mutual information ranking to `[stat features + concept scores]`.
   - Outputs: `zfmis_ranking_ddi.csv`, `selected_features_ddi.csv`.

10. **Decision Tree and RuleFit are trained**
    - File: `ss_virulex/ddi_experiment.py`
    - Function: `_train_ddi_model_comparison`
    - Settings: `svis_statistical_only`, `concept_only`, `ss_virulex_fused`.
    - Decision Tree: `_train_decision_tree_setting`
    - RuleFit: `_run_rulefit_for_setting` calls `ss_virulex/run_rulefit_imodels.py`.

11. **Rules are extracted**
    - Decision Tree rules: `ss_virulex/rule_models.py::decision_tree_rules`
    - RuleFit rules: `ss_virulex/run_rulefit_imodels.py::_rules_text`
    - Outputs: `dt_rules_ddi.txt`, `rulefit_rules_ddi.txt`.

12. **SFMOV and concept-aware heatmaps are generated**
    - File: `ss_virulex/ddi_experiment.py`
    - Function: `_generate_ddi_heatmaps`
    - Helpers: `visual_utils.py::_image_stat_sfmov`, `_top_concepts`; `concept_salience.py::ConceptGradCAMSalience`, `concept_salience_weighted_sfmov`
    - Output folder: `outputs/ss_virulex_fusion/heatmaps_ddi/`.

13. **Safety checks and report are created**
    - File: `ss_virulex/ddi_experiment.py`
    - Functions: `_write_safety_checks`, `_write_ddi_report`
    - Outputs: `safety_checks_ddi.json`, `experiment_report_ddi.md`.

## 7. Output File Explanations

| Output | Why It Exists | Code That Creates It | Contents | Use in Analysis/Thesis |
|---|---|---|---|---|
| `outputs/ss_virulex_fusion/ddi_metadata.csv` | Single source of truth for DDI images and split. | `ddi_dataset.py::prepare_ddi_dataset` | 433 rows; `image_id`, `image_path`, `class_name`, `true_label`, `label`, `DDI_ID`, disease, skin tone, split. | Report dataset size, split, class balance; verify no branch mismatch. |
| `outputs/svis_rulex_baseline/ddi_statistical_features.csv` | SVIS statistical branch output. | `svis_export.py::export_svis_from_image_metadata` | 433 rows; identity columns, 26 `stat_*` features, empty `sfmov_heatmap_path`, split/class columns. | Statistical-only baseline and fused feature source. |
| `outputs/med_micn_baseline/ddi_concept_labels.csv` | Real DDI/SkinCon concept label export. | `ddi_dataset.py::export_ddi_concept_outputs` | 13 real concept labels and label-as-score values from annotations; empty heatmap/rule columns. | Document concept supervision source; input to concept encoder training. |
| `outputs/med_micn_baseline/ddi_concept_outputs.csv` | Learned concept branch output. | `ddi_concept_training.py::train_ddi_concept_encoder` | 13 continuous learned concept scores and 13 thresholded predicted concept labels. | Use as final concept branch output for fusion, rules, heatmaps. |
| `outputs/ss_virulex_fusion/fused_features_ddi.csv` | Joined SS-VIRULEX feature table. | `fusion.py::fuse_baseline_outputs` | 433 rows; 26 stats, 13 concept scores, 13 concept labels, identity/split columns. | Main data table for fused model analysis. |
| `outputs/ss_virulex_fusion/zfmis_ranking_ddi.csv` | Augmented ZFMIS ranking. | `zfmis.py::run_augmented_zfmis` | 39 candidate rows; feature type, zero fraction, MI score, rank, selected flag. | Thesis table for feature selection and concept/statistical contribution. |
| `outputs/ss_virulex_fusion/selected_features_ddi.csv` | Model-ready selected feature matrix. | `ddi_experiment.py::_add_selected_concept_labels` | 433 rows; selected stats, selected concept scores, selected concept labels, identity/split columns. | Input to fused Decision Tree and RuleFit. |
| `outputs/ss_virulex_fusion/dt_rules_ddi.txt` | Human-readable Decision Tree rules. | `ddi_experiment.py::_train_decision_tree_setting`, `rule_models.py::decision_tree_rules` | Rule sections for statistical-only, concept-only, and fused Decision Trees. | Thesis examples of interpretable rules. |
| `outputs/ss_virulex_fusion/rulefit_rules_ddi.txt` | Human-readable RuleFit rules. | `run_rulefit_imodels.py`, combined by `ddi_experiment.py::_run_rulefit_for_setting` | RuleFit rule sections for three model settings. | Thesis examples of sparse additive rule model. |
| `outputs/ss_virulex_fusion/metrics_ddi.csv` | Model comparison table. | `ddi_experiment.py::_train_ddi_model_comparison` | Accuracy, macro precision, macro recall, macro F1, AUC, confusion matrix for six models. | Main quantitative result table. |
| `outputs/ss_virulex_fusion/predictions_ddi.csv` | Per-test-image predictions. | `ddi_experiment.py::_train_ddi_model_comparison` | 87 test rows; true label and prediction/probability columns for all six models. | Error analysis, heatmap case selection. |
| `outputs/ss_virulex_fusion/feature_importance_ddi.csv` | Feature importance summary. | `ddi_experiment.py::_train_ddi_model_comparison`, RuleFit runner | Decision Tree importances and RuleFit importances. | Interpret selected features and rule drivers. |
| `outputs/ss_virulex_fusion/confusion_matrices_ddi/` | Separate confusion matrix files. | `ddi_experiment.py::_write_confusion_matrices` | One CSV per model setting. | Thesis confusion matrix tables/plots. |
| `outputs/ss_virulex_fusion/heatmaps_ddi/` | Visual explanation outputs. | `ddi_experiment.py::_generate_ddi_heatmaps`; `concept_salience.py::ConceptGradCAMSalience` | Original images, baseline SFMOV overlays, concept Grad-CAM salience overlays, concept-aware overlays, `heatmap_cases_ddi.csv`. | Qualitative explanation figures showing both statistical attention and named-concept spatial salience. |
| `outputs/ss_virulex_fusion/safety_checks_ddi.json` | Run integrity verification. | `ddi_experiment.py::_write_safety_checks` | Flags confirming no proxy/random concept scores, no class-label leakage, stratified split, aligned image IDs. | Methods appendix/reproducibility evidence. |
| `outputs/ss_virulex_fusion/experiment_report_ddi.md` | Concise run report. | `ddi_experiment.py::_write_ddi_report` | Dataset, concept method, outputs, metrics, best model, selected features, rules, concept encoder metrics, limitations. | Direct thesis draft material. |

## 8. Current Metrics Comparison

Latest `outputs/ss_virulex_fusion/metrics_ddi.csv`:

| Model | Accuracy | Precision Macro | Recall Macro | F1 Macro | AUC |
|---|---:|---:|---:|---:|---:|
| SVIS statistical-only Decision Tree | 0.5747 | 0.4239 | 0.4390 | 0.4285 | 0.4671 |
| Concept-only Decision Tree | 0.6092 | 0.4989 | 0.4990 | 0.4976 | 0.5535 |
| SS-VIRULEX fused Decision Tree | 0.6552 | 0.5617 | 0.5552 | 0.5567 | 0.5842 |
| SVIS statistical-only RuleFit | 0.6322 | 0.5303 | 0.5271 | 0.5272 | 0.5903 |
| Concept-only RuleFit | 0.7011 | 0.5957 | 0.5516 | 0.5447 | 0.5903 |
| SS-VIRULEX fused RuleFit | 0.6897 | 0.5841 | 0.5555 | 0.5538 | 0.6581 |

Interpretation:

- SS-VIRULEX fused Decision Tree is better than both Decision Tree baselines on accuracy, precision, recall, F1, and AUC.
- SS-VIRULEX fused RuleFit is better than SVIS RuleFit on accuracy, F1, and AUC.
- SS-VIRULEX fused RuleFit has better F1 and AUC than concept-only RuleFit, but slightly lower accuracy and precision.
- Highest overall accuracy is concept-only RuleFit (`0.7011`).
- Highest overall F1-macro is SS-VIRULEX fused Decision Tree (`0.5567`).
- Highest overall AUC is SS-VIRULEX fused RuleFit (`0.6581`).

## 9. Current Model Definition

The current model is best described as:

**SS-VIRULEX using an SVIS-RULEX-style statistical branch and a Med-MICN-style supervised DDI concept encoder trained from real SkinCon/DDI concept labels, fused through augmented ZFMIS and interpretable Decision Tree/RuleFit rule models.**

It should not be described as an exact original Med-MICN + original SVIS-RULEX execution, because:

- the original SVIS notebook code is preserved but not directly executed in the DDI run;
- no original pretrained Med-MICN DDI checkpoint is available locally;
- the concept encoder is an additive SS-VIRULEX implementation trained from the available DDI concept labels;
- neural-symbolic reasoning exists in the local Med-MICN codebase but is not active in the current DDI SS-VIRULEX run.

Thesis-safe wording:

> In the DDI experiment, SS-VIRULEX was implemented as an additive hybrid framework combining an SVIS-RULEX-style MobileNetV2 statistical feature branch with a Med-MICN-inspired concept branch. Since no pretrained Med-MICN checkpoint was available in the local repository, a supervised concept encoder was trained from the real DDI/SkinCon concept annotations to produce continuous concept probabilities. These concept scores were fused with the 26 statistical features, passed into augmented ZFMIS, and used by interpretable Decision Tree and RuleFit models to generate semantically grounded statistical rules. For visual explanation, the top learned concept is localized using concept-specific Grad-CAM over MobileNetV2 feature maps and fused with the SFMOV-style statistical heatmap.

## 10. Known Limitations and Deviations

To perfectly match the uploaded architecture, these would need to be improved or explicitly described as adaptations:

1. **Original Med-MICN checkpoint absent.** Current concept branch is trained locally from DDI labels rather than loading an official pretrained Med-MICN checkpoint.
2. **Neural-symbolic reasoning inactive.** The original Med-MICN `ConceptReasoningLayer` path is not called in the DDI SS-VIRULEX runner.
3. **SFMOV concept salience is model-derived, not manually segmented.** DDI heatmaps now use concept-specific Grad-CAM from the trained concept encoder, which is stronger than scalar concept weighting but still not equivalent to expert pixel-level concept masks.
4. **Shared feature extraction is architectural, not a single shared runtime tensor.** SVIS and concept branches both use MobileNetV2 features over the same images, but they are computed through separate functions.
5. **Rules can be long.** Decision Tree rules preserve readable names but can be lengthy because the tree depth is still relatively high.
6. **DDI class imbalance remains.** The full DDI usable set is 311 benign and 122 malignant, so macro metrics are more informative than accuracy alone.

## 11. What Remains To Change For a Perfect Match

Optional future improvements:

- integrate the original Med-MICN neural-symbolic component into the DDI run and export neural-symbolic rules;
- if available, load official Med-MICN trained checkpoints instead of training a local Keras concept encoder;
- if expert spatial annotations become available, validate or replace Grad-CAM concept salience with pixel-level concept masks;
- reduce Decision Tree depth or add pruning for shorter thesis-friendly rules;
- render confusion matrices and metrics as publication-ready plots.
