"""Shared visual explanation helpers for DDI SS-VIRULEX workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.tree import DecisionTreeClassifier, _tree

from .schemas import concept_name_from_score_column, concept_score_columns


def _load_heatmap_image(image_path: str, image_size: int = 224) -> tuple[Image.Image, np.ndarray]:
    with Image.open(image_path) as image:
        rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    gray = np.asarray(rgb.convert("L"), dtype=float) / 255.0
    return rgb, gray


def _image_stat_sfmov(gray: np.ndarray) -> np.ndarray:
    size = 13
    mean = ndimage.uniform_filter(gray, size=size)
    mean2 = ndimage.uniform_filter(gray**2, size=size)
    mean3 = ndimage.uniform_filter(gray**3, size=size)
    variance = np.maximum(mean2 - mean**2, 0.0)
    std = np.sqrt(variance)
    skew = np.abs((mean3 - 3 * mean * mean2 + 2 * mean**3) / (std**3 + 1e-8))
    entropy = _local_entropy(gray, size=size, bins=16)
    return _normalise(0.40 * _normalise(mean) + 0.30 * _normalise(skew) + 0.30 * _normalise(entropy))


def _local_entropy(gray: np.ndarray, size: int, bins: int) -> np.ndarray:
    quantized = np.clip((gray * bins).astype(int), 0, bins - 1)
    entropy = np.zeros_like(gray, dtype=float)
    for idx in range(bins):
        prob = ndimage.uniform_filter((quantized == idx).astype(float), size=size)
        entropy -= prob * np.log(prob + 1e-12)
    return entropy


def _concept_aware_map(sfmov: np.ndarray, gray: np.ndarray, top_score: float) -> np.ndarray:
    density = _normalise(gray)
    return _normalise((1.0 - 0.35) * sfmov + 0.35 * sfmov * (1.0 + float(top_score) * density))


def _save_overlay(original: Image.Image, heatmap: np.ndarray, output_path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(original)
    ax.imshow(heatmap, cmap="jet", alpha=0.50)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=160)
    plt.close(fig)


def _top_concepts(row: pd.Series, top_k: int) -> list[tuple[str, float]]:
    scores = []
    for col in concept_score_columns(row.index):
        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        if pd.notna(value):
            scores.append((concept_name_from_score_column(col), float(value)))
    return sorted(scores, key=lambda item: item[1], reverse=True)[:top_k]


def _sample_decision_rule(
    classifier: DecisionTreeClassifier,
    row: pd.Series,
    feature_names: list[str],
    class_names: Iterable[object],
) -> str:
    tree = classifier.tree_
    node = 0
    conditions: list[str] = []
    while tree.feature[node] != _tree.TREE_UNDEFINED:
        feature = feature_names[tree.feature[node]]
        threshold = tree.threshold[node]
        value = float(pd.to_numeric(pd.Series([row.get(feature, 0.0)]), errors="coerce").fillna(0.0).iloc[0])
        if value <= threshold:
            conditions.append(f"{feature} <= {threshold:.4f}")
            node = tree.children_left[node]
        else:
            conditions.append(f"{feature} > {threshold:.4f}")
            node = tree.children_right[node]
    labels = list(class_names)
    predicted = labels[int(np.argmax(tree.value[node][0]))]
    return f"IF {' AND '.join(conditions) if conditions else 'TRUE'} THEN {predicted}"


def _safe_stem(value: object) -> str:
    text = str(value)
    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in text)[:160]


def _normalise(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    low = float(np.nanmin(arr))
    high = float(np.nanmax(arr))
    if high - low <= 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - low) / (high - low)
