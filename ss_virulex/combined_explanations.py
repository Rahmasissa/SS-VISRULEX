"""Combined thesis-ready SS-VIRULEX explanation figures."""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image


COMBINED_EXPLANATION_COLUMN = "combined_explanation_path"


def create_combined_explanation_figures(
    manifest: pd.DataFrame,
    output_dir: str | Path,
    *,
    dpi: int = 300,
    max_score_bars: int = 6,
) -> pd.DataFrame:
    """Create one combined three-panel explanation figure per manifest row.

    The function consumes already generated artifacts from the heatmap manifest:
    the saved SS-VIRULEX heatmap image, the applied rule text, and the named
    concept scores. It does not recompute heatmaps, rules, or concept scores.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    result = manifest.copy()
    if COMBINED_EXPLANATION_COLUMN not in result.columns:
        result[COMBINED_EXPLANATION_COLUMN] = pd.NA

    for idx, row in result.iterrows():
        image_id = _row_text(row, "image_id") or _fallback_image_id(row, idx)
        figure_path = output_path / f"{_safe_stem(image_id)}_ss_virulex_combined_explanation.png"
        _save_combined_figure(row, figure_path, dpi=dpi, max_score_bars=max_score_bars)
        result.at[idx, COMBINED_EXPLANATION_COLUMN] = str(figure_path)

    return result


def _save_combined_figure(row: pd.Series, output_path: Path, *, dpi: int, max_score_bars: int) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(18, 6), facecolor="white")
    grid = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.25, 1.0, 1.05],
        left=0.035,
        right=0.985,
        top=0.80,
        bottom=0.10,
        wspace=0.24,
    )
    rule_ax = fig.add_subplot(grid[0, 0])
    heatmap_ax = fig.add_subplot(grid[0, 1])
    score_ax = fig.add_subplot(grid[0, 2])

    image_id = _row_text(row, "image_id") or output_path.stem
    fig.suptitle(
        f"SS-VIRULEX Explanations: {image_id}",
        fontsize=20,
        fontweight="bold",
        color="#0B2E78",
        y=0.94,
    )

    _draw_rule_panel(rule_ax, row)
    _draw_heatmap_panel(heatmap_ax, row)
    _draw_score_panel(score_ax, row, max_score_bars=max_score_bars)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def _draw_rule_panel(ax, row: pd.Series) -> None:
    _prepare_text_panel(ax, "Final Prediction + Readable Rule")
    true_label = _label_text(row.get("true_label")) or "not recorded"
    final_pred = _first_label(row, ["final_predicted_label", "ss_virulex_fused_rulefit_prediction", "predicted_label"])
    final_source = _prediction_source_label(_row_text(row, "prediction_source"))
    rule_pred = _first_label(row, ["readable_rule_prediction", "decision_tree_predicted_label", "predicted_label"])
    rule = _row_text(row, "readable_rule") or _row_text(row, "applied_rule") or "No applied rule was recorded for this image."
    rule_source = _readable_rule_source_label(_row_text(row, "readable_rule_source"))
    feature_types = _row_text(row, "feature_types_used") or _rule_feature_types(rule)
    wrapped_rule = _wrap_rule(rule, width=52, max_lines=13)
    rule_status = _status_text(true_label, rule_pred)
    rule_line_label = "Matching readable rule" if rule_status == "[CORRECT]" else "Shown readable rule"

    header = (
        f"Image ID: {_row_text(row, 'image_id') or 'not recorded'}\n"
        f"True label: {true_label}\n"
        f"Final fused prediction: {final_source} = {final_pred or 'not recorded'}"
        f" {_status_text(true_label, final_pred)}\n"
        f"{rule_line_label}: {rule_source} = {rule_pred or 'not recorded'}"
        f" {rule_status}\n"
        f"Feature types in shown rule: {feature_types}\n\n"
        f"Shown {rule_source} rule path:\n"
    )
    ax.text(
        0.04,
        0.92,
        header + wrapped_rule,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10.5,
        color="#18212F",
        linespacing=1.45,
        family="DejaVu Sans",
    )


def _draw_heatmap_panel(ax, row: pd.Series) -> None:
    _prepare_image_panel(ax, "Concept-Annotated Heatmap")
    heatmap_path = _first_existing_path(
        [
            _row_text(row, "ss_virulex_heatmap_path"),
            _row_text(row, "concept_salience_path"),
            _row_text(row, "sfmov_heatmap_path"),
        ]
    )
    if heatmap_path is None:
        _draw_missing_message(ax, "Heatmap image not found.")
        return

    with Image.open(heatmap_path) as image:
        ax.imshow(image.convert("RGB"))
    ax.axis("off")


def _draw_score_panel(ax, row: pd.Series, *, max_score_bars: int) -> None:
    ax.set_title("Top Detected Concepts", fontsize=15, fontweight="bold", color="#0B2E78", pad=14)
    scores = _parse_concept_scores(row)
    if not scores:
        ax.axis("off")
        _draw_missing_message(ax, "No named concept scores recorded.")
        return

    items = scores[:max_score_bars]
    names = [_wrap_label(name, width=20) for name, _ in items]
    values = np.asarray([score for _, score in items], dtype=float)
    y_positions = np.arange(len(items))
    colors = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#E45756", "#B279A2"][: len(items)]

    ax.barh(y_positions, values, color=colors, edgecolor="#2F3A45", linewidth=0.6)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.22, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=9)
  
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#A7AFB8")

    finite_values = values[np.isfinite(values)]
    max_value = float(finite_values.max()) if finite_values.size else 1.0
    x_max = 1.0 if max_value <= 1.0 else max_value * 1.15
    ax.set_xlim(0.0, max(x_max, 1e-6))
    offset = max(x_max * 0.015, 0.01)
    for y_pos, value in zip(y_positions, values):
        label_x = min(float(value) + offset, x_max * 0.98)
        ax.text(label_x, y_pos, f"{float(value):.3f}", va="center", ha="left", fontsize=9.5, color="#18212F")


def _prepare_text_panel(ax, title: str) -> None:
    ax.set_title(title, fontsize=15, fontweight="bold", color="#0B2E78", pad=14)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#F8FAFC")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#D4DAE2")
        spine.set_linewidth(1.2)


def _prepare_image_panel(ax, title: str) -> None:
    ax.set_title(title, fontsize=15, fontweight="bold", color="#0B2E78", pad=14)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_missing_message(ax, message: str) -> None:
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        va="center",
        ha="center",
        fontsize=11,
        color="#5D6673",
    )


def _parse_concept_scores(row: pd.Series) -> list[tuple[str, float]]:
    raw = row.get("top_concept_scores")
    scores: dict[str, float] = {}
    if isinstance(raw, str) and raw.strip():
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                scores.update(
                    {
                        str(name): float(value)
                        for name, value in payload.items()
                        if _is_number(value)
                    }
                )
        except json.JSONDecodeError:
            scores.update(_parse_score_pairs(raw))

    top_concept = _row_text(row, "top_concept")
    top_score = row.get("top_concept_score")
    if top_concept and _is_number(top_score):
        scores.setdefault(top_concept, float(top_score))

    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def _parse_score_pairs(raw: str) -> dict[str, float]:
    pairs: dict[str, float] = {}
    for chunk in raw.split(","):
        if ":" not in chunk:
            continue
        name, value = chunk.split(":", 1)
        value = value.strip()
        if _is_number(value):
            pairs[name.strip()] = float(value)
    return pairs


def _first_existing_path(paths: Iterable[str]) -> Path | None:
    for raw_path in paths:
        if not raw_path:
            continue
        path = Path(raw_path)
        if path.exists():
            return path
    return None


def _row_text(row: pd.Series, key: str) -> str:
    value = row.get(key)
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _first_label(row: pd.Series, keys: list[str]) -> str:
    for key in keys:
        label = _label_text(row.get(key))
        if label:
            return label
    return ""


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


def _status_text(true_label: str, predicted_label: str) -> str:
    if not true_label or not predicted_label:
        return ""
    return "[CORRECT]" if true_label == predicted_label else "[INCORRECT]"


def _prediction_source_label(source: str) -> str:
    labels = {
        "ss_virulex_fused_rulefit": "Fused RuleFit",
        "ss_virulex_fused_decision_tree": "Fused Decision Tree",
    }
    return labels.get(source, source or "not recorded")


def _readable_rule_source_label(source: str) -> str:
    labels = {
        "ss_virulex_fused_rulefit": "Fused RuleFit",
        "ss_virulex_fused_decision_tree": "Fused Decision Tree",
    }
    return labels.get(source, source or "Fused Decision Tree")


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


def _fallback_image_id(row: pd.Series, idx: object) -> str:
    image_path = _row_text(row, "image_path")
    if image_path:
        return Path(image_path).stem
    return f"case_{idx}"


def _wrap_rule(rule: str, *, width: int, max_lines: int) -> str:
    normalized = rule.replace(" THEN ", "\nTHEN ").replace(" AND ", "\nAND ").replace(" and ", "\nAND ")
    wrapped_lines: list[str] = []
    for line in normalized.splitlines():
        wrapped_lines.extend(textwrap.wrap(line, width=width) or [""])
    if len(wrapped_lines) > max_lines:
        wrapped_lines = wrapped_lines[: max_lines - 1] + ["..."]
    return "\n".join(wrapped_lines)


def _wrap_label(label: str, *, width: int) -> str:
    return "\n".join(textwrap.wrap(label, width=width) or [label])


def _is_number(value: object) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _safe_stem(value: object) -> str:
    text = str(value)
    stem = "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in text)
    return stem[:160] or "case"
