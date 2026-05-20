"""Spatial concept salience maps for SS-VIRULEX heatmaps."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import mobilenet_v2_no_top_weights_arg
from .schemas import clean_name, normalize_image_path


class ConceptGradCAMSalience:
    """Generate concept-specific Grad-CAM maps from the trained DDI concept head.

    The DDI concept encoder is trained on globally pooled MobileNetV2 features.
    For visualisation, this class rebuilds the MobileNetV2 convolutional path,
    applies the saved feature scaler and concept head, then differentiates a
    named concept probability with respect to the last convolutional feature map.
    """

    def __init__(self, model_dir: str | Path, concept_names: list[str], image_size: int = 224) -> None:
        self.model_dir = Path(model_dir)
        self.concept_names = list(concept_names)
        self.image_size = int(image_size)
        self._tf = None
        self._load_img = None
        self._img_to_array = None
        self._preprocess_input = None
        self._mobilenet = None
        self._concept_model = None
        self._scaler = None
        self._concept_index = {clean_name(name): idx for idx, name in enumerate(self.concept_names)}
        self._load()

    def salience_for_image(self, image_path: str | Path, concept_name: str) -> tuple[np.ndarray, float]:
        """Return a normalized 224x224 salience map and concept probability."""
        concept_key = clean_name(concept_name)
        if concept_key not in self._concept_index:
            raise KeyError(f"Unknown concept for salience map: {concept_name}")
        concept_idx = self._concept_index[concept_key]
        batch = self._load_preprocessed_image(image_path)

        tf = self._tf
        with tf.GradientTape() as tape:
            conv_features = self._mobilenet(batch, training=False)
            tape.watch(conv_features)
            pooled = tf.reduce_mean(conv_features, axis=(1, 2))
            scaled = self._scale_features(pooled)
            concept_scores = self._concept_model(scaled, training=False)
            target_score = concept_scores[:, concept_idx]

        gradients = tape.gradient(target_score, conv_features)
        if gradients is None:
            raise RuntimeError(f"Could not compute concept gradients for {concept_name}.")
        weights = tf.reduce_mean(gradients, axis=(1, 2))
        cam = tf.reduce_sum(weights[:, None, None, :] * conv_features, axis=-1)[0]
        cam = tf.nn.relu(cam).numpy()
        cam = _normalize(cam)
        cam = _resize_map(cam, self.image_size)
        return cam, float(target_score.numpy()[0])

    def _load(self) -> None:
        tf, load_img, img_to_array, preprocess_input = _import_tensorflow()
        self._tf = tf
        self._load_img = load_img
        self._img_to_array = img_to_array
        self._preprocess_input = preprocess_input

        model_path = self.model_dir / "ddi_concept_encoder.keras"
        scaler_path = self.model_dir / "feature_scaler.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"Concept encoder model not found: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"Concept feature scaler not found: {scaler_path}")

        self._mobilenet = tf.keras.applications.MobileNetV2(
            input_shape=(self.image_size, self.image_size, 3),
            include_top=False,
            weights=mobilenet_v2_no_top_weights_arg("imagenet"),
            pooling=None,
        )
        self._concept_model = tf.keras.models.load_model(model_path)
        with scaler_path.open("rb") as handle:
            self._scaler = pickle.load(handle)

    def _load_preprocessed_image(self, image_path: str | Path):
        image_path = normalize_image_path(image_path)
        image = self._load_img(image_path, target_size=(self.image_size, self.image_size), color_mode="rgb")
        array = self._img_to_array(image)
        return self._preprocess_input(np.expand_dims(array, axis=0))

    def _scale_features(self, pooled_features):
        tf = self._tf
        mean = tf.constant(np.asarray(self._scaler.mean_, dtype="float32"))
        scale = np.asarray(self._scaler.scale_, dtype="float32")
        scale = np.where(scale == 0, 1.0, scale)
        scale_tensor = tf.constant(scale)
        return (pooled_features - mean) / scale_tensor


def concept_salience_weighted_sfmov(
    sfmov: np.ndarray,
    concept_salience: np.ndarray,
    concept_score: float,
    alpha: float = 0.45,
) -> np.ndarray:
    """Fuse SFMOV with a spatial concept salience map."""
    sfmov_norm = _normalize(sfmov)
    salience_norm = _normalize(concept_salience)
    score = float(np.clip(concept_score, 0.0, 1.0))
    concept_weight = _normalize(sfmov_norm * (1.0 + score * salience_norm))
    return _normalize((1.0 - alpha) * sfmov_norm + alpha * concept_weight)


class ExpertMaskSalience:
    """Load expert concept masks when pixel-level annotations are available."""

    def __init__(
        self,
        mask_dir: str | Path | None = None,
        manifest_csv: str | Path | None = None,
        image_size: int = 224,
    ) -> None:
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.manifest_csv = Path(manifest_csv) if manifest_csv else None
        self.image_size = int(image_size)
        self._records: dict[tuple[str, str], Path] = {}
        if self.manifest_csv:
            self._load_manifest()

    def salience_for_row(self, row, concept_name: str) -> tuple[np.ndarray | None, Path | None]:
        concept_key = clean_name(concept_name)
        image_id = str(row.get("image_id", "")).strip()
        image_path = normalize_image_path(row.get("image_path", ""))
        candidates: list[Path] = []
        if image_id:
            manifest_path = self._records.get((image_id, concept_key))
            if manifest_path:
                candidates.append(manifest_path)
        if self.mask_dir:
            stems = [image_id]
            if image_path:
                stems.append(Path(image_path).stem)
            for stem in [item for item in stems if item]:
                candidates.extend(self._candidate_paths(stem, concept_key))
        for path in candidates:
            if path.exists():
                return _load_mask(path, self.image_size), path
        return None, None

    def _load_manifest(self) -> None:
        if not self.manifest_csv or not self.manifest_csv.exists():
            raise FileNotFoundError(f"Expert concept mask manifest not found: {self.manifest_csv}")
        manifest = pd.read_csv(self.manifest_csv, dtype=str)
        concept_col = _first_existing(manifest.columns, ["concept", "concept_name", "label", "name"])
        path_col = _first_existing(manifest.columns, ["mask_path", "path", "mask", "file"])
        id_col = _first_existing(manifest.columns, ["image_id", "id", "DDI_ID"])
        if not concept_col or not path_col or not id_col:
            raise ValueError(
                "Expert mask manifest must contain image_id/id, concept/concept_name, and mask_path/path columns."
            )
        base = self.manifest_csv.parent
        for _, row in manifest.iterrows():
            image_id = str(row[id_col]).strip()
            concept_key = clean_name(row[concept_col])
            mask_path = Path(str(row[path_col]).strip())
            if not mask_path.is_absolute():
                mask_path = base / mask_path
            self._records[(image_id, concept_key)] = mask_path

    def _candidate_paths(self, stem: str, concept_key: str) -> list[Path]:
        assert self.mask_dir is not None
        names = [
            f"{stem}_{concept_key}",
            f"{stem}_{concept_key}_mask",
            f"{stem}_mask_{concept_key}",
            f"{stem}-{concept_key}",
            f"{stem}-{concept_key}-mask",
        ]
        extensions = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]
        return [self.mask_dir / f"{name}{ext}" for name in names for ext in extensions]


def salience_mask_metrics(salience: np.ndarray, expert_mask: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    salience_binary = _normalize(salience) >= threshold
    mask_binary = _normalize(expert_mask) >= threshold
    intersection = float(np.logical_and(salience_binary, mask_binary).sum())
    union = float(np.logical_or(salience_binary, mask_binary).sum())
    salience_sum = float(salience_binary.sum())
    mask_sum = float(mask_binary.sum())
    iou = intersection / union if union else 0.0
    dice = (2.0 * intersection) / (salience_sum + mask_sum) if (salience_sum + mask_sum) else 0.0
    coverage = intersection / mask_sum if mask_sum else 0.0
    return {"salience_mask_iou": iou, "salience_mask_dice": dice, "salience_mask_coverage": coverage}


def _import_tensorflow():
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        from tensorflow.keras.preprocessing.image import img_to_array, load_img
    except Exception as exc:
        raise ImportError("Spatial concept salience requires tensorflow/keras.") from exc
    return tf, load_img, img_to_array, preprocess_input


def _resize_map(cam: np.ndarray, image_size: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(np.uint8(_normalize(cam) * 255.0), mode="L")
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=float) / 255.0


def _load_mask(path: Path, image_size: int) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as image:
        gray = image.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
    return _normalize(np.asarray(gray, dtype=float))


def _first_existing(columns, candidates: list[str]) -> str | None:
    normalized = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    return None


def _normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    min_value = float(np.nanmin(arr))
    max_value = float(np.nanmax(arr))
    if not np.isfinite(min_value) or not np.isfinite(max_value) or max_value - min_value < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - min_value) / (max_value - min_value)
