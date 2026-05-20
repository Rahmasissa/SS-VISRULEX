"""SS-VIRULEX integration layer.

This package is intentionally additive.  It reads/export baseline outputs from
SVIS-RULEX and Med-MICN, then builds the fused Semantic-Statistical Visual
Interpretable Rule-based Explainer pipeline on top of those outputs.
"""

__all__ = [
    "config",
    "concept_salience",
    "ddi_dataset",
    "ddi_mask_alignment",
    "ddi_concept_training",
    "ddi_experiment",
    "ddi_plots",
    "schemas",
    "svis_export",
    "med_micn_export",
    "fusion",
    "zfmis",
    "rule_models",
    "sfmov",
    "visual_utils",
]
