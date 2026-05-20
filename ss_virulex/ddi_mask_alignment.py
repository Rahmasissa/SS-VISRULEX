"""Lesion-mask alignment evaluation for DDI SS-VIRULEX heatmaps.

This module evaluates model-derived visual explanations against available
pixel-level lesion masks. It does not train a segmentation model and does not
turn attribution maps into clinical segmentations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .concept_salience import ConceptGradCAMSalience, concept_salience_weighted_sfmov
from .config import DEFAULT_DERMATOLOGY_CONCEPTS, ddi_layout_for_run
from .schemas import normalize_image_path
from .visual_utils import _image_stat_sfmov, _load_heatmap_image, _save_overlay


DEFAULT_METHODS = ("sfmov", "concept_salience", "ss_virulex_concept_aware")
DEFAULT_THRESHOLD_GRID = tuple(round(value, 2) for value in np.linspace(0.1, 0.9, 9))


@dataclass(frozen=True)
class DDIMaskAlignmentConfig:
    heatmap_manifest_csv: Path = field(default_factory=lambda: ddi_layout_for_run().heatmaps / "heatmap_cases_ddi.csv")
    metadata_csv: Path = field(default_factory=lambda: ddi_layout_for_run().dataset / "ddi_metadata.csv")
    mask_root: Path | None = None
    mask_manifest_csv: Path | None = None
    concept_model_dir: Path | None = field(default_factory=lambda: ddi_layout_for_run().concept_model)
    output_dir: Path = field(default_factory=lambda: ddi_layout_for_run().lesion_mask_alignment)
    concept_names: tuple[str, ...] = field(default_factory=lambda: tuple(DEFAULT_DERMATOLOGY_CONCEPTS))
    image_size: int = 224
    positive_mask_values: tuple[int, ...] | None = (1, 255)
    methods: tuple[str, ...] = DEFAULT_METHODS
    threshold: float = 0.5
    threshold_grid: tuple[float, ...] = DEFAULT_THRESHOLD_GRID
    save_overlays: bool = True
    save_numeric_maps: bool = True


def evaluate_ddi_mask_alignment(config: DDIMaskAlignmentConfig) -> dict[str, object]:
    """Evaluate DDI heatmaps against externally supplied lesion masks."""
    _validate_config(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(config.heatmap_manifest_csv, dtype={"image_id": str})
    metadata = pd.read_csv(config.metadata_csv, dtype={"image_id": str})
    cases = _attach_metadata(manifest, metadata)
    mask_lookup = DDILesionMaskLookup(mask_root=config.mask_root, manifest_csv=config.mask_manifest_csv)

    needs_concept_map = any(method in {"concept_salience", "ss_virulex_concept_aware"} for method in config.methods)
    salience_model, salience_model_error = _load_salience_model(config, needs_concept_map)

    metrics_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []
    error_rows: list[dict[str, object]] = []

    maps_dir = config.output_dir / "numeric_maps"
    overlays_dir = config.output_dir / "overlays"
    if config.save_numeric_maps:
        maps_dir.mkdir(parents=True, exist_ok=True)
    if config.save_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    for _, row in cases.iterrows():
        image_id = str(row.get("image_id", "")).strip()
        mask_path = mask_lookup.resolve(row)
        if mask_path is None:
            missing_rows.append(_case_info(row) | {"reason": "no_matching_mask"})
            continue

        try:
            lesion_mask = load_lesion_mask(
                mask_path,
                image_size=config.image_size,
                positive_values=config.positive_mask_values,
            )
            original, gray = _load_heatmap_image(str(row["image_path"]))
        except Exception as exc:
            error_rows.append(_case_info(row) | {"mask_path": str(mask_path), "stage": "load", "error": str(exc)})
            continue

        generated_maps: dict[str, np.ndarray] = {}
        try:
            sfmov = _image_stat_sfmov(gray)
            if "sfmov" in config.methods:
                generated_maps["sfmov"] = sfmov
        except Exception as exc:
            error_rows.append(_case_info(row) | {"mask_path": str(mask_path), "stage": "sfmov", "error": str(exc)})
            continue

        if needs_concept_map:
            if salience_model is None:
                error_rows.append(
                    _case_info(row)
                    | {
                        "mask_path": str(mask_path),
                        "stage": "concept_salience_model",
                        "error": salience_model_error or "concept salience model unavailable",
                    }
                )
            else:
                top_concept = str(row.get("top_concept", "")).strip()
                if top_concept and top_concept != "no_concept":
                    try:
                        concept_salience, concept_score = salience_model.salience_for_image(row["image_path"], top_concept)
                        if "concept_salience" in config.methods:
                            generated_maps["concept_salience"] = concept_salience
                        if "ss_virulex_concept_aware" in config.methods:
                            generated_maps["ss_virulex_concept_aware"] = concept_salience_weighted_sfmov(
                                sfmov,
                                concept_salience,
                                concept_score,
                            )
                    except Exception as exc:
                        error_rows.append(
                            _case_info(row)
                            | {
                                "mask_path": str(mask_path),
                                "stage": "concept_salience",
                                "top_concept": top_concept,
                                "error": str(exc),
                            }
                        )

        for method, salience_map in generated_maps.items():
            base = _case_info(row) | {
                "map_method": method,
                "mask_path": str(mask_path),
                "positive_mask_values": _positive_values_label(config.positive_mask_values),
            }
            metrics = salience_mask_alignment_metrics(
                salience_map,
                lesion_mask,
                threshold=config.threshold,
                threshold_grid=config.threshold_grid,
            )
            metrics_rows.append(base | metrics)
            threshold_rows.extend(
                base | {"threshold": item["threshold"], "threshold_iou": item["iou"], "threshold_dice": item["dice"]}
                for item in _threshold_metrics(salience_map, lesion_mask, config.threshold_grid)
            )

            stem = _safe_stem(f"{image_id}_{method}")
            if config.save_numeric_maps:
                np.save(maps_dir / f"{stem}.npy", _normalize(salience_map).astype("float32"))
            if config.save_overlays:
                _save_overlay(original, _normalize(salience_map), overlays_dir / f"{stem}_overlay.png", method)
                _save_overlay(original, lesion_mask.astype(float), overlays_dir / f"{stem}_lesion_mask.png", "lesion mask")

    metrics = pd.DataFrame(metrics_rows)
    thresholds = pd.DataFrame(threshold_rows)
    missing = pd.DataFrame(missing_rows)
    errors = pd.DataFrame(error_rows)
    summary = _summarize_metrics(metrics)

    metrics_path = config.output_dir / "per_image_mask_alignment_ddi.csv"
    summary_path = config.output_dir / "summary_mask_alignment_ddi.csv"
    thresholds_path = config.output_dir / "threshold_mask_alignment_ddi.csv"
    missing_path = config.output_dir / "missing_masks_ddi.csv"
    errors_path = config.output_dir / "mask_alignment_errors_ddi.csv"
    manifest_path = config.output_dir / "mask_alignment_manifest.json"

    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    thresholds.to_csv(thresholds_path, index=False)
    missing.to_csv(missing_path, index=False)
    errors.to_csv(errors_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "method": "lesion_mask_aligned_visual_explanation_evaluation",
                "heatmap_manifest_csv": str(config.heatmap_manifest_csv),
                "metadata_csv": str(config.metadata_csv),
                "mask_root": str(config.mask_root) if config.mask_root else None,
                "mask_manifest_csv": str(config.mask_manifest_csv) if config.mask_manifest_csv else None,
                "concept_model_dir": str(config.concept_model_dir) if config.concept_model_dir else None,
                "methods": list(config.methods),
                "threshold": config.threshold,
                "threshold_grid": list(config.threshold_grid),
                "positive_mask_values": _positive_values_label(config.positive_mask_values),
                "evaluated_rows": int(len(metrics)),
                "missing_mask_rows": int(len(missing)),
                "error_rows": int(len(errors)),
                "clinical_validity_claim": False,
                "claim_scope": "attribution-to-lesion-mask alignment, not clinical diagnosis",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "metrics_csv": metrics_path,
        "summary_csv": summary_path,
        "threshold_csv": thresholds_path,
        "missing_masks_csv": missing_path,
        "errors_csv": errors_path,
        "manifest_json": manifest_path,
        "evaluated_rows": int(len(metrics)),
        "summary": summary,
    }


class DDILesionMaskLookup:
    """Find DDI lesion masks by image id, DDI filename, or image basename."""

    def __init__(self, mask_root: Path | None = None, manifest_csv: Path | None = None) -> None:
        self.mask_root = Path(mask_root) if mask_root else None
        self.manifest_csv = Path(manifest_csv) if manifest_csv else None
        self._records: dict[str, list[Path]] = {}
        if self.manifest_csv:
            self._load_manifest()
        if self.mask_root:
            self._index_root()

    def resolve(self, row: pd.Series) -> Path | None:
        candidates: list[Path] = []
        for key in _row_mask_keys(row):
            candidates.extend(self._records.get(key, []))
        existing = _dedupe_paths(path for path in candidates if path.exists())
        if not existing:
            return None
        return sorted(existing, key=lambda path: _mask_rank(path, row))[0]

    def _load_manifest(self) -> None:
        if not self.manifest_csv or not self.manifest_csv.exists():
            raise FileNotFoundError(f"Mask manifest not found: {self.manifest_csv}")
        manifest = pd.read_csv(self.manifest_csv, dtype=str)
        path_col = _first_existing(manifest.columns, ["mask_path", "path", "mask", "file", "label_path"])
        id_col = _first_existing(manifest.columns, ["image_id", "id", "DDI_ID", "DDI_file", "image_file", "image_path"])
        if not path_col or not id_col:
            raise ValueError("Mask manifest must contain an image id/file column and a mask_path/path column.")
        base = self.manifest_csv.parent
        for _, row in manifest.iterrows():
            raw_path = str(row[path_col]).strip()
            if not raw_path or raw_path.lower() == "nan":
                continue
            mask_path = Path(raw_path)
            if not mask_path.is_absolute():
                mask_path = base / mask_path
            for key in _mask_keys(row[id_col]):
                self._records.setdefault(key, []).append(mask_path)

    def _index_root(self) -> None:
        if not self.mask_root or not self.mask_root.exists():
            raise FileNotFoundError(f"Mask root not found: {self.mask_root}")
        extensions = {".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        for path in self.mask_root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            for key in _mask_keys(path.name):
                self._records.setdefault(key, []).append(path)


def load_lesion_mask(
    mask_path: str | Path,
    image_size: int = 224,
    positive_values: tuple[int, ...] | None = (1, 255),
) -> np.ndarray:
    """Load a binary lesion mask from sDDI/FEDD .npy labels or image masks."""
    path = Path(mask_path)
    if path.suffix.lower() == ".npy":
        values = np.load(path)
    elif path.suffix.lower() == ".npz":
        archive = np.load(path)
        first_key = sorted(archive.files)[0]
        values = archive[first_key]
    else:
        from PIL import Image

        with Image.open(path) as image:
            values = np.asarray(image.convert("L"))

    values = np.asarray(values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[..., 0]
    elif values.ndim == 3:
        values = values[..., 0]
    if positive_values is None:
        mask = values > 0
    else:
        mask = np.isin(values, np.asarray(positive_values))
    return _resize_binary_mask(mask, image_size)


def salience_mask_alignment_metrics(
    salience: np.ndarray,
    lesion_mask: np.ndarray,
    threshold: float = 0.5,
    threshold_grid: tuple[float, ...] = DEFAULT_THRESHOLD_GRID,
) -> dict[str, float]:
    """Compute attribution-to-mask alignment metrics for one salience map."""
    salience_norm = _normalize(salience)
    mask = np.asarray(lesion_mask).astype(bool)
    threshold_metrics = _single_threshold_metrics(salience_norm, mask, threshold)
    grid = _threshold_metrics(salience_norm, mask, threshold_grid)
    best = max(grid, key=lambda item: item["iou"]) if grid else {"threshold": threshold, "iou": np.nan, "dice": np.nan}

    salience_sum = float(np.sum(salience_norm))
    mask_sum = float(np.sum(mask))
    mass_inside = float(np.sum(salience_norm[mask]) / salience_sum) if salience_sum > 1e-12 else 0.0
    outside = ~mask
    mean_inside = float(np.mean(salience_norm[mask])) if mask.any() else np.nan
    mean_outside = float(np.mean(salience_norm[outside])) if outside.any() else np.nan
    contrast = mean_inside - mean_outside if np.isfinite(mean_inside) and np.isfinite(mean_outside) else np.nan
    return {
        "threshold": float(threshold),
        "salience_mask_iou": threshold_metrics["iou"],
        "salience_mask_dice": threshold_metrics["dice"],
        "salience_mask_precision": threshold_metrics["precision"],
        "salience_mask_coverage": threshold_metrics["coverage"],
        "salience_area_fraction": threshold_metrics["salience_area_fraction"],
        "mask_area_fraction": float(mask_sum / mask.size) if mask.size else np.nan,
        "best_iou": float(best["iou"]),
        "best_iou_threshold": float(best["threshold"]),
        "best_dice_at_best_iou": float(best["dice"]),
        "pointing_game_hit": float(_pointing_game_hit(salience_norm, mask)),
        "center_of_mass_hit": float(_center_of_mass_hit(salience_norm, mask)),
        "salience_mass_inside_mask": mass_inside,
        "mean_salience_inside_mask": mean_inside,
        "mean_salience_outside_mask": mean_outside,
        "inside_outside_salience_contrast": contrast,
        "pixel_auc": _safe_pixel_auc(salience_norm, mask),
    }


def _validate_config(config: DDIMaskAlignmentConfig) -> None:
    if not config.heatmap_manifest_csv.exists():
        raise FileNotFoundError(f"Heatmap manifest not found: {config.heatmap_manifest_csv}")
    if not config.metadata_csv.exists():
        raise FileNotFoundError(f"DDI metadata CSV not found: {config.metadata_csv}")
    if not config.mask_root and not config.mask_manifest_csv:
        raise ValueError("Provide --mask-root or --mask-manifest-csv for lesion-mask alignment evaluation.")
    unknown = set(config.methods) - set(DEFAULT_METHODS)
    if unknown:
        raise ValueError(f"Unknown alignment map methods: {sorted(unknown)}")


def _attach_metadata(manifest: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    keep = [
        col
        for col in ["image_id", "DDI_ID", "DDI_file", "split", "disease", "skin_tone", "image_path", "true_label"]
        if col in metadata.columns
    ]
    cases = manifest.merge(metadata[keep], on="image_id", how="left", suffixes=("", "_metadata"))
    for column in ["image_path", "true_label", "split"]:
        metadata_col = f"{column}_metadata"
        if metadata_col in cases.columns:
            cases[column] = cases[column].combine_first(cases[metadata_col]) if column in cases.columns else cases[metadata_col]
            cases = cases.drop(columns=[metadata_col])
    return cases


def _load_salience_model(
    config: DDIMaskAlignmentConfig,
    needed: bool,
) -> tuple[ConceptGradCAMSalience | None, str]:
    if not needed:
        return None, ""
    if not config.concept_model_dir:
        return None, "concept model directory was not provided"
    try:
        return (
            ConceptGradCAMSalience(
                model_dir=config.concept_model_dir,
                concept_names=list(config.concept_names),
                image_size=config.image_size,
            ),
            "",
        )
    except Exception as exc:
        return None, str(exc)


def _case_info(row: pd.Series) -> dict[str, object]:
    return {
        "image_id": row.get("image_id"),
        "image_path": row.get("image_path"),
        "DDI_file": row.get("DDI_file"),
        "true_label": row.get("true_label"),
        "predicted_label": row.get("predicted_label"),
        "split": row.get("split"),
        "top_concept": row.get("top_concept"),
        "top_concept_score": row.get("top_concept_score"),
    }


def _threshold_metrics(salience: np.ndarray, mask: np.ndarray, thresholds: tuple[float, ...]) -> list[dict[str, float]]:
    salience_norm = _normalize(salience)
    mask_binary = np.asarray(mask).astype(bool)
    return [
        {"threshold": float(threshold), **_single_threshold_metrics(salience_norm, mask_binary, threshold)}
        for threshold in thresholds
    ]


def _single_threshold_metrics(salience: np.ndarray, mask: np.ndarray, threshold: float) -> dict[str, float]:
    salience_binary = _normalize(salience) >= float(threshold)
    mask_binary = np.asarray(mask).astype(bool)
    intersection = float(np.logical_and(salience_binary, mask_binary).sum())
    union = float(np.logical_or(salience_binary, mask_binary).sum())
    salience_sum = float(salience_binary.sum())
    mask_sum = float(mask_binary.sum())
    iou = intersection / union if union else 0.0
    dice = (2.0 * intersection) / (salience_sum + mask_sum) if (salience_sum + mask_sum) else 0.0
    precision = intersection / salience_sum if salience_sum else 0.0
    coverage = intersection / mask_sum if mask_sum else 0.0
    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "coverage": float(coverage),
        "salience_area_fraction": float(salience_sum / salience_binary.size) if salience_binary.size else np.nan,
    }


def _pointing_game_hit(salience: np.ndarray, mask: np.ndarray) -> bool:
    if not mask.any() or salience.size == 0:
        return False
    peak = np.unravel_index(int(np.argmax(salience)), salience.shape)
    return bool(mask[peak])


def _center_of_mass_hit(salience: np.ndarray, mask: np.ndarray) -> bool:
    total = float(np.sum(salience))
    if total <= 1e-12 or not mask.any():
        return False
    yy, xx = np.indices(salience.shape)
    y = int(np.clip(round(float(np.sum(yy * salience) / total)), 0, salience.shape[0] - 1))
    x = int(np.clip(round(float(np.sum(xx * salience) / total)), 0, salience.shape[1] - 1))
    return bool(mask[y, x])


def _safe_pixel_auc(salience: np.ndarray, mask: np.ndarray) -> float:
    y_true = np.asarray(mask).astype(int).reshape(-1)
    if len(np.unique(y_true)) < 2:
        return np.nan
    try:
        from sklearn.metrics import roc_auc_score

        return float(roc_auc_score(y_true, _normalize(salience).reshape(-1)))
    except Exception:
        return np.nan


def _summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    numeric_cols = [
        "salience_mask_iou",
        "salience_mask_dice",
        "salience_mask_precision",
        "salience_mask_coverage",
        "best_iou",
        "pointing_game_hit",
        "center_of_mass_hit",
        "salience_mass_inside_mask",
        "inside_outside_salience_contrast",
        "pixel_auc",
    ]
    rows: list[dict[str, object]] = []
    for method, group in metrics.groupby("map_method"):
        row: dict[str, object] = {"map_method": method, "n": int(len(group))}
        for column in numeric_cols:
            values = pd.to_numeric(group[column], errors="coerce")
            row[f"mean_{column}"] = float(values.mean()) if values.notna().any() else np.nan
            row[f"median_{column}"] = float(values.median()) if values.notna().any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values("map_method")


def _resize_binary_mask(mask: np.ndarray, image_size: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray(np.uint8(mask.astype(bool) * 255), mode="L")
    resized = image.resize((image_size, image_size), Image.Resampling.NEAREST)
    return np.asarray(resized) > 0


def _row_mask_keys(row: pd.Series) -> list[str]:
    values = [
        row.get("image_id"),
        row.get("DDI_file"),
        row.get("image_path"),
        row.get("original_image_path"),
    ]
    ddi_id = row.get("DDI_ID")
    if pd.notna(ddi_id):
        try:
            values.append(f"{int(float(ddi_id)):06d}")
        except (TypeError, ValueError):
            values.append(ddi_id)
    result: list[str] = []
    for value in values:
        result.extend(_mask_keys(value))
    return list(dict.fromkeys(result))


def _mask_keys(value: object) -> list[str]:
    if value is None:
        return []
    text = normalize_image_path(value)
    if not text or text.lower() == "nan":
        return []
    raw_values = [text, Path(text).name, Path(text).stem]
    keys: list[str] = []
    for raw in raw_values:
        key = _canonical_mask_key(raw)
        if not key:
            continue
        keys.append(key)
        if key.startswith("ddi_"):
            keys.append(key[len("ddi_") :])
        else:
            keys.append(f"ddi_{key}")
    return list(dict.fromkeys(keys))


def _canonical_mask_key(value: object) -> str:
    text = normalize_image_path(value).strip().lower()
    if not text or text == "nan":
        return ""
    text = Path(text).name
    for suffix in [".npy", ".npz", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        while text.endswith(suffix):
            text = text[: -len(suffix)]
    for suffix in [
        "_segmentation",
        "_lesion",
        "_lesion_mask",
        "_lesion_label",
        "_mask",
        "_label",
        "_labels",
        "-segmentation",
        "-lesion",
        "-lesion-mask",
        "-lesion-label",
        "-mask",
        "-label",
        "-labels",
    ]:
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text.strip("_-")


def _first_existing(columns, candidates: list[str]) -> str | None:
    normalized = {str(column).strip().lower(): column for column in columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    return None


def _dedupe_paths(paths) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def _mask_rank(path: Path, row: pd.Series) -> tuple[int, int, str]:
    split = str(row.get("split", "")).lower()
    parts = {part.lower() for part in path.parts}
    path_text = str(path).lower()
    score = 0
    if split and split in parts:
        score -= 50
    if split == "test" and ("test" in path_text or "testing" in path_text):
        score -= 25
    if split == "train" and ("train" in path_text or "training" in path_text):
        score -= 25
    if "unbalanced" in parts or "larger" in parts:
        score -= 5
    return score, len(path.parts), str(path)


def _normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    min_value = float(np.nanmin(arr))
    max_value = float(np.nanmax(arr))
    if not np.isfinite(min_value) or not np.isfinite(max_value) or max_value - min_value < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - min_value) / (max_value - min_value)


def _safe_stem(value: object) -> str:
    text = str(value).strip().replace("\\", "/")
    text = Path(text).name if "/" in text else text
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in text).strip("_") or "unnamed"


def _positive_values_label(values: tuple[int, ...] | None) -> str:
    return "nonzero" if values is None else ",".join(str(value) for value in values)
