"""SVIS-RULEX baseline export helpers.

The existing SVIS-RULEX implementation is notebook-based and saves intermediate
artifacts in several formats.  This module does not replace those notebooks; it
normalizes their outputs into the SS-VIRULEX baseline CSV contract.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import mobilenet_v2_no_top_weights_arg
from .schemas import (
    BASE_COLUMNS,
    STAT_FEATURES_26,
    SVIS_PREDICTION_COLUMN,
    infer_image_id,
    normalize_image_path,
    stat_column_name,
)


def _safe_vector(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.array([0.0], dtype=float)
    return arr


def _safe_entropy(values: np.ndarray, base: float | None = None) -> float:
    arr = np.abs(_safe_vector(values)) + 1e-12
    total = arr.sum()
    if total <= 0:
        return 0.0
    p = arr / total
    logs = np.log(p)
    entropy = -float(np.sum(p * logs))
    if base == 2:
        entropy /= np.log(2)
    return entropy


def _safe_skew(values: np.ndarray) -> float:
    arr = _safe_vector(values)
    std = float(np.std(arr))
    if std <= 1e-12:
        return 0.0
    centered = arr - float(np.mean(arr))
    return float(np.mean(centered**3) / (std**3))


def _safe_kurtosis(values: np.ndarray) -> float:
    arr = _safe_vector(values)
    std = float(np.std(arr))
    if std <= 1e-12:
        return 0.0
    centered = arr - float(np.mean(arr))
    return float(np.mean(centered**4) / (std**4) - 3.0)


def _safe_autocorrelation(values: np.ndarray) -> float:
    arr = _safe_vector(values)
    if arr.size < 2:
        return 0.0
    left = arr[:-1]
    right = arr[1:]
    if np.std(left) <= 1e-12 or np.std(right) <= 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def compute_statistical_features(features: np.ndarray) -> pd.DataFrame:
    """Compute the 26 SVIS-RULEX statistical features from deep vectors."""
    rows: list[dict[str, float]] = []
    for feature in features:
        f = _safe_vector(feature)
        mean = float(np.mean(f))
        std = float(np.std(f))
        median = float(np.median(f))
        rows.append(
            {
                "stat_mean": mean,
                "stat_std": std,
                "stat_variance": float(np.var(f)),
                "stat_median": median,
                "stat_range": float(np.ptp(f)),
                "stat_skewness": _safe_skew(f),
                "stat_kurtosis": _safe_kurtosis(f),
                "stat_entropy": _safe_entropy(f),
                "stat_energy": float(np.sum(f**2)),
                "stat_contrast": float(std**2),
                "stat_mean_abs_dev": float(np.mean(np.abs(f - mean))),
                "stat_min": float(np.min(f)),
                "stat_max": float(np.max(f)),
                "stat_iqr": float(np.percentile(f, 75) - np.percentile(f, 25)),
                "stat_percentile_25": float(np.percentile(f, 25)),
                "stat_percentile_50": float(np.percentile(f, 50)),
                "stat_percentile_75": float(np.percentile(f, 75)),
                "stat_snr": float(mean / (std + 1e-6)),
                "stat_cv": float(std / (mean + 1e-6)),
                "stat_autocorrelation": _safe_autocorrelation(f),
                "stat_shannon_entropy": _safe_entropy(f, base=2),
                "stat_root_mean_square": float(np.sqrt(np.mean(f**2))),
                "stat_harmonic_mean": float(len(f) / np.sum(1.0 / (f + 1e-6))),
                "stat_geometric_mean": float(np.exp(np.mean(np.log(np.abs(f) + 1e-6)))),
                "stat_std_error_mean": float(std / np.sqrt(len(f))),
                "stat_median_abs_dev": float(np.median(np.abs(f - median))),
            }
        )
    return pd.DataFrame(rows, columns=STAT_FEATURES_26)


def labels_to_1d(labels: np.ndarray | Sequence[object]) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim > 1 and arr.shape[1] > 1:
        return np.argmax(arr, axis=1)
    return arr.reshape(-1)


def load_deep_feature_pickle(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an SVIS-RULEX pickle containing ``(features, labels)``."""
    with Path(path).open("rb") as handle:
        features, labels = pickle.load(handle)
    return np.asarray(features), labels_to_1d(labels)


def normalize_statistical_table(df: pd.DataFrame, label_column: str = "label") -> pd.DataFrame:
    """Rename known SVIS statistical columns to the canonical ``stat_*`` schema."""
    renamed: dict[str, str] = {}
    for column in df.columns:
        if column == label_column:
            renamed[column] = "true_label"
        elif column in BASE_COLUMNS or column == SVIS_PREDICTION_COLUMN:
            renamed[column] = column
        elif column.startswith("stat_"):
            renamed[column] = stat_column_name(column.removeprefix("stat_"))
        else:
            candidate = stat_column_name(column)
            if candidate in STAT_FEATURES_26:
                renamed[column] = candidate
    normalized = df.rename(columns=renamed)
    keep = [col for col in normalized.columns if col in BASE_COLUMNS or col == SVIS_PREDICTION_COLUMN or col in STAT_FEATURES_26]
    return normalized[keep].copy()


def _add_identity_columns(
    df: pd.DataFrame,
    split: str,
    image_manifest: pd.DataFrame | None = None,
) -> pd.DataFrame:
    result = df.copy()
    if image_manifest is not None:
        manifest = image_manifest.reset_index(drop=True)
        for column in ["image_id", "image_path"]:
            if column in manifest.columns and column not in result.columns:
                result[column] = manifest[column].iloc[: len(result)].values
    if "image_path" not in result.columns:
        result["image_path"] = ""
    result["image_path"] = result["image_path"].map(normalize_image_path)
    if "image_id" not in result.columns:
        result["image_id"] = [
            infer_image_id(path, f"{split}_{idx:06d}") for idx, path in enumerate(result["image_path"])
        ]
    if "split" not in result.columns:
        result["split"] = split
    return result


def export_svis_from_stat_csvs(
    stat_csvs: Mapping[str, str | Path],
    output_csv: str | Path,
    label_column: str = "label",
    image_manifests: Mapping[str, str | Path] | None = None,
    heatmap_manifest_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Export SVIS statistical CSVs into one baseline table.

    ``stat_csvs`` should map split names such as ``train``, ``val`` and ``test``
    to CSV files produced by the original notebooks.
    """
    frames: list[pd.DataFrame] = []
    for split, csv_path in stat_csvs.items():
        df = pd.read_csv(csv_path)
        normalized = normalize_statistical_table(df, label_column=label_column)
        manifest = None
        if image_manifests and split in image_manifests:
            manifest = pd.read_csv(image_manifests[split])
        frames.append(_add_identity_columns(normalized, split=split, image_manifest=manifest))

    result = pd.concat(frames, ignore_index=True)
    if SVIS_PREDICTION_COLUMN not in result.columns:
        result[SVIS_PREDICTION_COLUMN] = pd.NA
    result = _attach_heatmap_paths(result, heatmap_manifest_csv)
    result = _order_svis_columns(result)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def export_svis_from_feature_pickles(
    feature_pickles: Mapping[str, str | Path],
    output_csv: str | Path,
    image_manifests: Mapping[str, str | Path] | None = None,
    heatmap_manifest_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Compute 26 statistics from SVIS deep-feature pickles and export CSV."""
    frames: list[pd.DataFrame] = []
    for split, pickle_path in feature_pickles.items():
        features, labels = load_deep_feature_pickle(pickle_path)
        stats = compute_statistical_features(features)
        stats["true_label"] = labels[: len(stats)]
        manifest = None
        if image_manifests and split in image_manifests:
            manifest = pd.read_csv(image_manifests[split])
        frames.append(_add_identity_columns(stats, split=split, image_manifest=manifest))

    result = pd.concat(frames, ignore_index=True)
    result[SVIS_PREDICTION_COLUMN] = pd.NA
    result = _attach_heatmap_paths(result, heatmap_manifest_csv)
    result = _order_svis_columns(result)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def export_svis_from_image_metadata(
    metadata_csv: str | Path,
    output_csv: str | Path,
    model_path: str | Path | None = None,
    feature_layer_name: str | None = None,
    image_size: tuple[int, int] = (224, 224),
    batch_size: int = 32,
    mobilenet_weights: str | None = "imagenet",
) -> pd.DataFrame:
    """Extract MobileNetV2/deep features from the metadata image list.

    When a custom SVIS-RULEX Keras model is supplied, features are extracted from
    ``feature_layer_name`` or ``layers[-4]``.  Without a custom model, ImageNet
    MobileNetV2 is used as a lightweight feature extractor so the integration
    pipeline can be debugged end-to-end on the uploaded ZIP.
    """
    tf, load_img, img_to_array, preprocess_input = _import_tensorflow_dependencies()
    metadata = pd.read_csv(metadata_csv)
    if "image_path" not in metadata.columns:
        raise ValueError("metadata_csv must contain an image_path column.")

    feature_model = _build_feature_model(
        tf=tf,
        model_path=model_path,
        feature_layer_name=feature_layer_name,
        image_size=image_size,
        mobilenet_weights=mobilenet_weights,
    )
    features = _predict_image_features(
        feature_model,
        metadata["image_path"].tolist(),
        load_img=load_img,
        img_to_array=img_to_array,
        preprocess_input=preprocess_input,
        image_size=image_size,
        batch_size=batch_size,
    )
    stats = compute_statistical_features(features)
    result = pd.DataFrame()
    result["image_id"] = metadata.get(
        "image_id",
        pd.Series([infer_image_id(path, f"image_{idx:06d}") for idx, path in enumerate(metadata["image_path"])]),
    )
    result["image_path"] = metadata["image_path"].map(normalize_image_path)
    if "label" in metadata.columns:
        result["true_label"] = metadata["label"]
    elif "true_label" in metadata.columns:
        result["true_label"] = metadata["true_label"]
    elif "class_name" in metadata.columns:
        result["true_label"] = metadata["class_name"]
    else:
        result["true_label"] = pd.NA
    if "class_name" in metadata.columns:
        result["class_name"] = metadata["class_name"]
    if "split" in metadata.columns:
        result["split"] = metadata["split"]
    result[SVIS_PREDICTION_COLUMN] = pd.NA
    result = pd.concat([result, stats], axis=1)
    result["sfmov_heatmap_path"] = pd.NA
    result = _order_svis_columns(result)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_csv, index=False)
    return result


def _attach_heatmap_paths(df: pd.DataFrame, heatmap_manifest_csv: str | Path | None) -> pd.DataFrame:
    result = df.copy()
    if "sfmov_heatmap_path" not in result.columns:
        result["sfmov_heatmap_path"] = pd.NA
    if not heatmap_manifest_csv:
        return result

    manifest = pd.read_csv(heatmap_manifest_csv)
    join_columns = [col for col in ["image_id", "image_path"] if col in manifest.columns and col in result.columns]
    if not join_columns or "sfmov_heatmap_path" not in manifest.columns:
        return result
    merged = result.merge(
        manifest[join_columns + ["sfmov_heatmap_path"]],
        on=join_columns,
        how="left",
        suffixes=("", "_manifest"),
    )
    merged["sfmov_heatmap_path"] = merged["sfmov_heatmap_path_manifest"].combine_first(
        merged["sfmov_heatmap_path"]
    )
    return merged.drop(columns=["sfmov_heatmap_path_manifest"])


def _order_svis_columns(df: pd.DataFrame) -> pd.DataFrame:
    preferred = BASE_COLUMNS + [SVIS_PREDICTION_COLUMN] + STAT_FEATURES_26 + ["sfmov_heatmap_path", "split"]
    ordered = [col for col in preferred if col in df.columns]
    rest = [col for col in df.columns if col not in ordered]
    return df[ordered + rest]


def _import_tensorflow_dependencies():
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        from tensorflow.keras.preprocessing.image import img_to_array, load_img
    except Exception as exc:
        raise ImportError(
            "SVIS image export requires tensorflow. Install/configure TensorFlow "
            "or provide precomputed SVIS statistical CSVs/pickles."
        ) from exc
    return tf, load_img, img_to_array, preprocess_input


def _build_feature_model(
    tf,
    model_path: str | Path | None,
    feature_layer_name: str | None,
    image_size: tuple[int, int],
    mobilenet_weights: str | None,
):
    if model_path:
        loaded_model = tf.keras.models.load_model(model_path)
        if feature_layer_name:
            output = loaded_model.get_layer(feature_layer_name).output
        else:
            output = loaded_model.layers[-4].output
        return tf.keras.Model(inputs=loaded_model.input, outputs=output)

    return tf.keras.applications.MobileNetV2(
        input_shape=(image_size[0], image_size[1], 3),
        include_top=False,
        weights=mobilenet_v2_no_top_weights_arg(mobilenet_weights),
        pooling="avg",
    )


def _predict_image_features(
    feature_model,
    image_paths: list[str],
    load_img,
    img_to_array,
    preprocess_input,
    image_size: tuple[int, int],
    batch_size: int,
) -> np.ndarray:
    all_features: list[np.ndarray] = []
    batch: list[np.ndarray] = []
    for image_path in image_paths:
        image = load_img(image_path, target_size=image_size, color_mode="rgb")
        arr = img_to_array(image)
        batch.append(arr)
        if len(batch) == batch_size:
            all_features.append(feature_model.predict(preprocess_input(np.asarray(batch)), verbose=0))
            batch = []
    if batch:
        all_features.append(feature_model.predict(preprocess_input(np.asarray(batch)), verbose=0))
    return np.concatenate(all_features, axis=0)
