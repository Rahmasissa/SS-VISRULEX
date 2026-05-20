"""Summary plots for DDI SS-VIRULEX runs."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DDIOutputLayout, ddi_layout_for_run
from .visual_utils import _safe_stem


def generate_ddi_summary_plots(layout: DDIOutputLayout) -> list[Path]:
    """Generate final result plots for a structured DDI run."""
    layout.ensure()
    paths: list[Path] = []
    paths.extend(_plot_metric_comparison(layout))
    paths.extend(_plot_confusion_matrices(layout))
    paths.extend(_plot_feature_importance(layout))
    paths.extend(_plot_zfmis_ranking(layout))
    paths.extend(_plot_concept_encoder_performance(layout))
    _write_manifest(layout, paths)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary plots for a structured DDI SS-VIRULEX run.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default=None, help="Structured DDI run name. Defaults to LATEST_RUN.txt.")
    args = parser.parse_args()
    paths = generate_ddi_summary_plots(ddi_layout_for_run(args.outputs_dir, args.run_name))
    print("Generated DDI summary plots:")
    for path in paths:
        print(f"  {path}")


def _plot_metric_comparison(layout: DDIOutputLayout) -> list[Path]:
    metrics_path = layout.final_metrics / "metrics_ddi.csv"
    if not metrics_path.exists():
        return []
    metrics = pd.read_csv(metrics_path)
    value_cols = [col for col in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "auc"] if col in metrics.columns]
    if metrics.empty or not value_cols:
        return []

    plt = _pyplot()
    frame = metrics[["model", *value_cols]].copy()
    frame["model"] = frame["model"].map(_pretty_model_name)
    x = np.arange(len(frame))
    width = min(0.16, 0.8 / max(len(value_cols), 1))
    fig, ax = plt.subplots(figsize=(12, 6))
    offsets = (np.arange(len(value_cols)) - (len(value_cols) - 1) / 2) * width
    for offset, column in zip(offsets, value_cols):
        ax.bar(x + offset, pd.to_numeric(frame[column], errors="coerce"), width=width, label=_pretty_metric_name(column))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("DDI Model Metric Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(frame["model"], rotation=30, ha="right")
    ax.legend(ncol=min(len(value_cols), 5), loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output = layout.final_plots / "metric_comparison_bar_chart.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [output]


def _plot_confusion_matrices(layout: DDIOutputLayout) -> list[Path]:
    matrices = _load_confusion_matrices(layout)
    if not matrices:
        return []
    plt = _pyplot()
    outputs: list[Path] = []
    for name, matrix in matrices:
        fig, ax = plt.subplots(figsize=(4.8, 4.2))
        _draw_confusion_matrix(ax, matrix, _pretty_model_name(name))
        fig.tight_layout()
        output = layout.final_plots / f"confusion_matrix_{_safe_stem(name)}.png"
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        outputs.append(output)

    columns = 2
    rows = math.ceil(len(matrices) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(10, 4.4 * rows))
    axes_array = np.asarray(axes).reshape(-1)
    for ax, (name, matrix) in zip(axes_array, matrices):
        _draw_confusion_matrix(ax, matrix, _pretty_model_name(name), colorbar=False)
    for ax in axes_array[len(matrices) :]:
        ax.axis("off")
    fig.tight_layout()
    combined = layout.final_plots / "confusion_matrix_heatmaps.png"
    fig.savefig(combined, dpi=180, bbox_inches="tight")
    plt.close(fig)
    outputs.append(combined)
    return outputs


def _load_confusion_matrices(layout: DDIOutputLayout) -> list[tuple[str, pd.DataFrame]]:
    metrics_path = layout.final_metrics / "metrics_ddi.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        matrices: list[tuple[str, pd.DataFrame]] = []
        for _, row in metrics.iterrows():
            matrix_values = _parse_confusion_matrix(row.get("confusion_matrix"))
            if matrix_values is None:
                continue
            label_count = len(matrix_values)
            labels = [str(idx) for idx in range(label_count)]
            matrix = pd.DataFrame(
                matrix_values,
                index=[f"true_{label}" for label in labels],
                columns=[f"predicted_{label}" for label in labels],
            )
            matrices.append((str(row.get("model", f"model_{len(matrices) + 1}")), matrix))
        if matrices:
            return matrices

    matrices = []
    for path in sorted(layout.final_confusion_matrices.glob("*.csv")):
        matrices.append((path.stem, pd.read_csv(path, index_col=0)))
    return matrices


def _parse_confusion_matrix(value: object) -> list[list[int]] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if not isinstance(value, (list, tuple)) or not value:
        return None
    matrix = []
    for row in value:
        if not isinstance(row, (list, tuple)):
            return None
        try:
            matrix.append([int(item) for item in row])
        except (TypeError, ValueError):
            return None
    return matrix if matrix else None


def _plot_feature_importance(layout: DDIOutputLayout) -> list[Path]:
    importance_path = layout.final_feature_importance / "feature_importance_ddi.csv"
    if not importance_path.exists():
        return []
    importance = pd.read_csv(importance_path)
    if importance.empty or "model" not in importance.columns or "feature" not in importance.columns:
        return []
    importance = importance.copy()
    importance["importance_score"] = pd.to_numeric(importance.get("importance"), errors="coerce")
    if "rulefit_importance" in importance.columns:
        importance["importance_score"] = importance["importance_score"].fillna(
            pd.to_numeric(importance["rulefit_importance"], errors="coerce")
        )
    importance = importance.dropna(subset=["importance_score"])
    importance = importance[importance["importance_score"] > 0]
    fused = importance[importance["model"].astype(str).str.contains("ss_virulex_fused", regex=False)].copy()
    if fused.empty:
        fused = importance.copy()
    models = fused["model"].drop_duplicates().tolist()[:2]
    if not models:
        return []

    plt = _pyplot()
    fig, axes = plt.subplots(len(models), 1, figsize=(10, max(4.8, 4.2 * len(models))))
    axes_array = np.asarray(axes).reshape(-1)
    for ax, model in zip(axes_array, models):
        top = fused[fused["model"] == model].sort_values("importance_score", ascending=False).head(15)
        top = top.iloc[::-1]
        ax.barh(top["feature"].map(_short_feature_name), top["importance_score"], color="#4269a8")
        ax.set_title(f"Top Feature Importance - {_pretty_model_name(model)}")
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    output = layout.final_plots / "feature_importance_top15.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [output]


def _plot_zfmis_ranking(layout: DDIOutputLayout) -> list[Path]:
    ranking_path = layout.zfmis / "zfmis_ranking_ddi.csv"
    if not ranking_path.exists():
        return []
    ranking = pd.read_csv(ranking_path)
    if ranking.empty or "mutual_info_score" not in ranking.columns:
        return []
    top = ranking.sort_values("rank").head(20).copy().iloc[::-1]
    colors = top.get("feature_type", pd.Series("", index=top.index)).map(
        lambda value: "#3b7d4f" if str(value).lower().startswith("concept") else "#7b4ea3"
    )
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"].map(_short_feature_name), pd.to_numeric(top["mutual_info_score"], errors="coerce"), color=colors)
    ax.set_title("Top ZFMIS Feature Ranking")
    ax.set_xlabel("Mutual Information Score")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    output = layout.final_plots / "zfmis_ranking_top20.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [output]


def _plot_concept_encoder_performance(layout: DDIOutputLayout) -> list[Path]:
    metrics_path = layout.concept_metrics / "ddi_concept_training_metrics.csv"
    if not metrics_path.exists():
        metrics_path = layout.concept_metrics / "ddi_concept_encoder_metrics.csv"
    if not metrics_path.exists():
        return []
    metrics = pd.read_csv(metrics_path)
    if metrics.empty or "target" not in metrics.columns:
        return []
    value_cols = [col for col in ["f1", "auc", "recall", "precision"] if col in metrics.columns]
    if not value_cols:
        return []
    frame = metrics[["target", *value_cols]].copy()
    frame["sort_score"] = pd.to_numeric(frame.get("f1"), errors="coerce").fillna(0)
    frame = frame.sort_values("sort_score", ascending=True)

    plt = _pyplot()
    y = np.arange(len(frame))
    height = min(0.18, 0.75 / max(len(value_cols), 1))
    fig, ax = plt.subplots(figsize=(11, 7))
    offsets = (np.arange(len(value_cols)) - (len(value_cols) - 1) / 2) * height
    for offset, column in zip(offsets, value_cols):
        ax.barh(y + offset, pd.to_numeric(frame[column], errors="coerce"), height=height, label=_pretty_metric_name(column))
    ax.set_xlim(0, 1)
    ax.set_yticks(y)
    ax.set_yticklabels(frame["target"])
    ax.set_xlabel("Score")
    ax.set_title("DDI Concept Encoder Performance")
    ax.legend(ncol=min(len(value_cols), 4), loc="lower right", frameon=False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    output = layout.final_plots / "concept_encoder_performance.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [output]


def _draw_confusion_matrix(ax, matrix: pd.DataFrame, title: str, colorbar: bool = True) -> None:
    plt = _pyplot()
    values = matrix.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="Blues")
    ax.set_title(title)
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_xticklabels([_clean_confusion_label(item) for item in matrix.columns], rotation=30, ha="right")
    ax.set_yticklabels([_clean_confusion_label(item) for item in matrix.index])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    threshold = values.max() / 2 if values.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{int(values[i, j])}",
                ha="center",
                va="center",
                color="white" if values[i, j] > threshold else "black",
                fontsize=10,
            )
    if colorbar:
        plt.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def _write_manifest(layout: DDIOutputLayout, paths: list[Path]) -> None:
    manifest = pd.DataFrame(
        {
            "plot_name": [path.name for path in paths],
            "plot_path": [str(path) for path in paths],
        }
    )
    manifest.to_csv(layout.final_plots / "plot_manifest.csv", index=False)


def _pyplot():
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _pretty_model_name(value: str) -> str:
    text = str(value).replace("_", " ")
    text = text.replace("ss virulex", "SS-VIRULEX").replace("svis", "SVIS")
    return " ".join(token if token in {"SS-VIRULEX", "SVIS"} else token.capitalize() for token in text.split())


def _pretty_metric_name(value: str) -> str:
    names = {
        "accuracy": "Accuracy",
        "precision_macro": "Precision",
        "recall_macro": "Recall",
        "f1_macro": "F1 Macro",
        "auc": "AUC",
        "f1": "F1",
        "recall": "Recall",
        "precision": "Precision",
    }
    return names.get(value, str(value).replace("_", " ").title())


def _short_feature_name(value: str) -> str:
    text = str(value)
    return text.replace("concept_", "concept: ").replace("_score", "").replace("_label", " label").replace("_", " ")


def _clean_confusion_label(value: str) -> str:
    return str(value).replace("true_", "").replace("predicted_", "").replace("_", " ").title()


if __name__ == "__main__":
    main()
