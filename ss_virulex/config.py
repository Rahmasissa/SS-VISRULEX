"""Configuration objects for SS-VIRULEX runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


DEFAULT_DERMATOLOGY_CONCEPTS = [
    "Vesicle",
    "Papule",
    "Exudate",
    "Fissure",
    "Xerosis",
    "Warty/Papillomatous",
    "Brown(Hyperpigmentation)",
    "Translucent",
    "White(Hypopigmentation)",
    "Erythema",
    "Wheal",
    "Pigmented",
    "Cyst",
]


MOBILENET_V2_NO_TOP_WEIGHTS_FILENAME = "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def mobilenet_v2_no_top_weights_arg(preferred: str | None = "imagenet") -> str | None:
    """Return a local MobileNetV2 no-top weights path when available.

    Keras normally resolves ``weights="imagenet"`` through its download helper.
    In sandboxed/offline runs this can fail even when the weight file is already
    cached, so SS-VIRULEX prefers an explicit local filepath when one exists.
    """
    if preferred != "imagenet":
        return preferred
    candidates = [
        Path.home() / ".keras" / "models" / MOBILENET_V2_NO_TOP_WEIGHTS_FILENAME,
        project_root() / "models" / "keras" / MOBILENET_V2_NO_TOP_WEIGHTS_FILENAME,
        project_root() / "models" / MOBILENET_V2_NO_TOP_WEIGHTS_FILENAME,
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return "imagenet"


def timestamped_run_name(prefix: str = "run") -> str:
    """Return a filesystem-safe timestamped run name."""
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


@dataclass
class DDIOutputLayout:
    """Self-contained output layout for one DDI SS-VIRULEX run."""

    base_dir: Path = Path("outputs")
    run_name: str = field(default_factory=lambda: timestamped_run_name("ddi"))

    @property
    def root(self) -> Path:
        return self.base_dir / "ss_virulex_ddi" / self.run_name

    @property
    def marker_path(self) -> Path:
        return self.base_dir / "ss_virulex_ddi" / "LATEST_RUN.txt"

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def dataset(self) -> Path:
        return self.root / "dataset"

    @property
    def statistical_branch(self) -> Path:
        return self.root / "statistical_branch"

    @property
    def statistical_features(self) -> Path:
        return self.statistical_branch / "features"

    @property
    def concept_branch(self) -> Path:
        return self.root / "concept_branch"

    @property
    def concept_labels(self) -> Path:
        return self.concept_branch / "labels"

    @property
    def concept_scores(self) -> Path:
        return self.concept_branch / "concept_scores"

    @property
    def concept_embeddings(self) -> Path:
        return self.concept_branch / "embeddings"

    @property
    def concept_model(self) -> Path:
        return self.concept_branch / "model"

    @property
    def concept_metrics(self) -> Path:
        return self.concept_branch / "metrics"

    @property
    def fusion(self) -> Path:
        return self.root / "fusion"

    @property
    def zfmis(self) -> Path:
        return self.root / "zfmis"

    @property
    def rule_based_modeling(self) -> Path:
        return self.root / "rule_based_modeling"

    @property
    def rule_inputs(self) -> Path:
        return self.rule_based_modeling / "inputs"

    @property
    def generated_rules(self) -> Path:
        return self.rule_based_modeling / "generated_rules"

    @property
    def rule_statistics(self) -> Path:
        return self.rule_based_modeling / "rule_statistics"

    @property
    def rule_predictions(self) -> Path:
        return self.rule_based_modeling / "predictions"

    @property
    def rule_metrics(self) -> Path:
        return self.rule_based_modeling / "metrics"

    @property
    def rule_feature_importance(self) -> Path:
        return self.rule_based_modeling / "feature_importance"

    @property
    def rule_logs(self) -> Path:
        return self.rule_based_modeling / "logs"

    @property
    def visual_explanations(self) -> Path:
        return self.root / "visual_explanations"

    @property
    def heatmaps(self) -> Path:
        return self.visual_explanations / "heatmaps"

    @property
    def lesion_mask_alignment(self) -> Path:
        return self.root / "lesion_mask_alignment"

    @property
    def final_results(self) -> Path:
        return self.root / "final_results"

    @property
    def final_predictions(self) -> Path:
        return self.final_results / "predictions"

    @property
    def final_metrics(self) -> Path:
        return self.final_results / "evaluation_metrics"

    @property
    def final_confusion_matrices(self) -> Path:
        return self.final_results / "confusion_matrices"

    @property
    def final_feature_importance(self) -> Path:
        return self.final_results / "feature_importance"

    @property
    def final_plots(self) -> Path:
        return self.final_results / "plots"

    @property
    def final_combined_explanations(self) -> Path:
        return self.final_results / "combined_explanations"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def ensure(self) -> None:
        for path in [
            self.config,
            self.dataset,
            self.statistical_features,
            self.concept_labels,
            self.concept_scores,
            self.concept_embeddings,
            self.concept_model,
            self.concept_metrics,
            self.fusion,
            self.zfmis,
            self.rule_inputs,
            self.generated_rules,
            self.rule_statistics,
            self.rule_predictions,
            self.rule_metrics,
            self.rule_feature_importance,
            self.rule_logs,
            self.heatmaps,
            self.lesion_mask_alignment,
            self.final_predictions,
            self.final_metrics,
            self.final_confusion_matrices,
            self.final_feature_importance,
            self.final_plots,
            self.final_combined_explanations,
            self.logs,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def write_latest_marker(self) -> None:
        self.marker_path.parent.mkdir(parents=True, exist_ok=True)
        self.marker_path.write_text(self.run_name + "\n", encoding="utf-8")


def latest_ddi_run_root(outputs_dir: Path = Path("outputs")) -> Path:
    """Resolve the most recent structured DDI run root."""
    base = outputs_dir / "ss_virulex_ddi"
    marker = base / "LATEST_RUN.txt"
    if marker.exists():
        run_name = marker.read_text(encoding="utf-8").strip()
        if run_name:
            return base / run_name
    candidates = [path for path in base.iterdir() if path.is_dir()] if base.exists() else []
    if candidates:
        return max(candidates, key=lambda path: path.stat().st_mtime)
    return base / "latest"


def ddi_layout_for_run(outputs_dir: Path = Path("outputs"), run_name: str | None = None) -> DDIOutputLayout:
    """Return a DDI layout for an explicit run or the latest available run."""
    if run_name is None:
        root = latest_ddi_run_root(outputs_dir)
        return DDIOutputLayout(base_dir=outputs_dir, run_name=root.name)
    return DDIOutputLayout(base_dir=outputs_dir, run_name=run_name)

