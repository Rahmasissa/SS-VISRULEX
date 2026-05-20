"""Concept-aware SFMOV visualisation for SS-VIRULEX.

The original SFMOV heatmap is kept as a baseline.  SS-VIRULEX adds a concept
weighting layer so the saved explanation can report both where the model
attends and which named concept contributes to the visual evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .schemas import concept_name_from_score_column, concept_score_columns, normalize_image_path


def generate_concept_aware_sfmov(
    fused_features: str | Path | pd.DataFrame,
    model_path: str | Path,
    output_dir: str | Path,
    image_path_column: str = "image_path",
    last_conv_layer_name: str = "Conv_1_bn",
    dense_layer_name: str | None = None,
    image_size: tuple[int, int] = (224, 224),
    alpha: float = 0.35,
    max_images: int | None = None,
) -> pd.DataFrame:
    """Generate baseline and concept-aware SFMOV heatmaps.

    If a spatial concept heatmap is available in ``concept_heatmap_path``, it is
    used as the concept salience map.  Otherwise the top concept score provides
    an image-level weighting term.
    """
    df = pd.read_csv(fused_features) if not isinstance(fused_features, pd.DataFrame) else fused_features.copy()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    tf, plt, cv2, load_img, img_to_array = _import_visual_dependencies()
    loaded_model = tf.keras.models.load_model(model_path)
    conv_layer_model = tf.keras.Model(
        inputs=loaded_model.input,
        outputs=loaded_model.get_layer(last_conv_layer_name).output,
    )
    dense_layer_model = None
    if dense_layer_name:
        dense_layer_model = tf.keras.Model(
            inputs=loaded_model.input,
            outputs=loaded_model.get_layer(dense_layer_name).output,
        )

    rows: list[dict[str, object]] = []
    work_df = df.head(max_images) if max_images else df
    for _, row in work_df.iterrows():
        image_path = normalize_image_path(row.get(image_path_column, ""))
        if not image_path or not Path(image_path).exists():
            continue
        image_id = str(row.get("image_id") or Path(image_path).stem)
        original_image, image_array = _load_image(load_img, img_to_array, image_path, image_size)
        conv_features = np.squeeze(conv_layer_model.predict(image_array, verbose=0))
        mean_map, skewness_map, entropy_map = _statistical_maps(conv_features)

        if dense_layer_model is not None:
            dense_features = np.asarray(dense_layer_model.predict(image_array, verbose=0)).reshape(-1)
            weights = _dense_stat_weights(dense_features)
        else:
            weights = np.array([1.0, 1.0, 1.0])

        baseline_map = _normalize(weights[0] * mean_map + weights[1] * skewness_map + weights[2] * entropy_map)
        baseline_resized = cv2.resize(baseline_map, (image_size[1], image_size[0]))

        top_concept, top_score = _top_concept(row)
        concept_salience = _concept_salience_map(row, baseline_resized, cv2, image_size)
        concept_aware = _normalize((1.0 - alpha) * baseline_resized + alpha * baseline_resized * (1.0 + concept_salience))

        baseline_path = output_path / f"{image_id}_sfmov_baseline.png"
        concept_path = output_path / f"{image_id}_ss_virulex_concept_aware_sfmov.png"
        _save_heatmap_figure(plt, original_image, baseline_resized, baseline_path, "SFMOV")
        _save_heatmap_figure(
            plt,
            original_image,
            concept_aware,
            concept_path,
            f"SS-VIRULEX SFMOV: {top_concept} ({top_score:.3f})",
        )
        rows.append(
            {
                "image_id": image_id,
                "image_path": image_path,
                "sfmov_heatmap_path": str(baseline_path),
                "ss_virulex_heatmap_path": str(concept_path),
                "top_concept": top_concept,
                "top_concept_score": top_score,
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.to_csv(output_path / "heatmap_manifest.csv", index=False)
    return manifest


def _import_visual_dependencies():
    try:
        import cv2
        import matplotlib.pyplot as plt
        import tensorflow as tf
        from tensorflow.keras.preprocessing.image import img_to_array, load_img
    except Exception as exc:
        raise ImportError(
            "Concept-aware SFMOV requires tensorflow, matplotlib, and opencv-python. "
            "Install/configure those dependencies or run the tabular SS-VIRULEX stages only."
        ) from exc
    return tf, plt, cv2, load_img, img_to_array


def _load_image(load_img, img_to_array, image_path: str, image_size: tuple[int, int]):
    original_image = load_img(image_path, target_size=image_size)
    image_array = img_to_array(original_image) / 255.0
    return original_image, np.expand_dims(image_array, axis=0)


def _statistical_maps(conv_features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if conv_features.ndim == 2:
        conv_features = conv_features[:, :, None]
    mean_map = np.zeros(conv_features.shape[:2], dtype=float)
    skewness_map = np.zeros(conv_features.shape[:2], dtype=float)
    entropy_map = np.zeros(conv_features.shape[:2], dtype=float)
    for idx in range(conv_features.shape[-1]):
        feature_map = np.asarray(conv_features[:, :, idx], dtype=float)
        mean_map += feature_map / conv_features.shape[-1]
        skewness_map += _safe_skew(feature_map.reshape(-1)) * feature_map
        entropy_map += _safe_entropy(feature_map.reshape(-1)) * feature_map
    return _normalize(mean_map), _normalize(skewness_map), _normalize(entropy_map)


def _dense_stat_weights(dense_features: np.ndarray) -> np.ndarray:
    mean = float(np.mean(dense_features))
    skew = _safe_skew(dense_features)
    entropy = _safe_entropy(dense_features)
    weights = np.abs(np.array([mean, skew, entropy], dtype=float))
    if weights.sum() <= 1e-12:
        return np.array([1.0, 1.0, 1.0])
    return weights / weights.sum()


def _safe_skew(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    std = float(np.std(arr))
    if std <= 1e-12:
        return 0.0
    return float(np.mean((arr - np.mean(arr)) ** 3) / (std**3))


def _safe_entropy(values: np.ndarray) -> float:
    arr = np.abs(np.asarray(values, dtype=float).reshape(-1)) + 1e-12
    total = arr.sum()
    if total <= 0:
        return 0.0
    p = arr / total
    return float(-np.sum(p * np.log(p)))


def _normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    min_value = float(np.nanmin(arr))
    max_value = float(np.nanmax(arr))
    if max_value - min_value <= 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - min_value) / (max_value - min_value)


def _top_concept(row: pd.Series) -> tuple[str, float]:
    scores = []
    for col in concept_score_columns(row.index):
        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        if pd.notna(value):
            scores.append((concept_name_from_score_column(col), float(value)))
    if not scores:
        return "no_concept_score", 0.0
    return max(scores, key=lambda item: item[1])


def _concept_salience_map(row: pd.Series, fallback_map: np.ndarray, cv2, image_size: tuple[int, int]) -> np.ndarray:
    heatmap_path = normalize_image_path(row.get("concept_heatmap_path", ""))
    if heatmap_path and Path(heatmap_path).exists():
        concept_map = cv2.imread(heatmap_path, cv2.IMREAD_GRAYSCALE)
        if concept_map is not None:
            concept_map = cv2.resize(concept_map.astype(float) / 255.0, (image_size[1], image_size[0]))
            return _normalize(concept_map)
    _, top_score = _top_concept(row)
    return np.full_like(fallback_map, fill_value=float(np.clip(top_score, 0.0, 1.0)))


def _save_heatmap_figure(plt, original_image, heatmap: np.ndarray, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.imshow(original_image)
    ax.imshow(heatmap, cmap="jet", alpha=0.5)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight", dpi=160)
    plt.close(fig)
