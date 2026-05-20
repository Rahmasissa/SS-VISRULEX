"""Single-image research inference for a saved DDI SS-VIRULEX run.

This command is intentionally separate from the evaluation pipeline. It does
not require a true label and does not rewrite the existing run artifacts.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

from .concept_salience import ConceptGradCAMSalience, concept_salience_weighted_sfmov
from .config import DEFAULT_DERMATOLOGY_CONCEPTS
from .ddi_experiment import _diagnosis_label, _rule_feature_types, _sample_decision_rule
from .schemas import (
    BASE_COLUMNS,
    MED_MICN_PREDICTION_COLUMN,
    SVIS_PREDICTION_COLUMN,
    concept_label_column,
    concept_score_column,
)
from .svis_export import (
    _build_feature_model,
    _import_tensorflow_dependencies,
    _predict_image_features,
    compute_statistical_features,
)
from .visual_utils import _concept_aware_map, _image_stat_sfmov, _load_heatmap_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one external dermatology image with a saved DDI SS-VIRULEX run.")
    parser.add_argument("--image", type=Path, required=True, help="External image path.")
    parser.add_argument("--run-root", type=Path, default=Path("outputs/ss_virulex_ddi/ddi_main"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output folder. Defaults to <run-root>/final_results/external_predictions/<image_id>.",
    )
    parser.add_argument("--image-id", help="Optional display/output ID. Defaults to the image filename stem.")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--top-k-concepts", type=int, default=6)
    parser.add_argument(
        "--spatial-concept-salience",
        dest="spatial_concept_salience",
        action="store_true",
        help="Also run concept Grad-CAM salience. This is slower and uses more memory.",
    )
    parser.add_argument("--no-spatial-concept-salience", dest="spatial_concept_salience", action="store_false")
    parser.set_defaults(spatial_concept_salience=False)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_external_image(
        image_path=args.image,
        run_root=args.run_root,
        output_dir=args.output_dir,
        image_id=args.image_id,
        random_seed=args.random_seed,
        image_size=args.image_size,
        top_k_concepts=args.top_k_concepts,
        spatial_concept_salience=args.spatial_concept_salience,
    )
    print(json.dumps(result, indent=2))


def predict_external_image(
    image_path: str | Path,
    run_root: str | Path,
    output_dir: str | Path | None = None,
    image_id: str | None = None,
    random_seed: int = 42,
    image_size: int = 224,
    top_k_concepts: int = 6,
    spatial_concept_salience: bool = False,
) -> dict[str, object]:
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

    image_path = Path(image_path).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    run_root = Path(run_root)
    selected_csv = run_root / "zfmis" / "selected_features_ddi.csv"
    concept_model_dir = run_root / "concept_branch" / "model"
    if not selected_csv.exists():
        raise FileNotFoundError(f"Missing selected features CSV: {selected_csv}")
    if not (concept_model_dir / "ddi_concept_encoder.keras").exists():
        raise FileNotFoundError(f"Missing concept encoder model in: {concept_model_dir}")

    image_id = image_id or image_path.stem
    output_path = Path(output_dir) if output_dir is not None else run_root / "final_results" / "external_predictions" / image_id
    output_path.mkdir(parents=True, exist_ok=True)

    selected = pd.read_csv(selected_csv, dtype={"image_id": str})
    concept_names = _load_concept_names(concept_model_dir)
    feature_vector = _extract_feature_vector(image_path, image_size=image_size)
    feature_row = _build_external_feature_row(
        image_id=image_id,
        image_path=image_path,
        feature_vector=feature_vector,
        concept_model_dir=concept_model_dir,
        concept_names=concept_names,
    )

    feature_cols = _selected_feature_columns(selected)
    missing = [col for col in feature_cols if col not in feature_row.columns]
    if missing:
        raise ValueError(f"External feature row is missing selected feature columns: {missing}")

    model, label_encoder = _fit_reconstructed_fused_tree(selected, feature_cols, random_seed=random_seed)
    x_external = feature_row[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pred_encoded = model.predict(x_external)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]
    proba_positive = _positive_probability(model, x_external)
    rule_path = _sample_decision_rule(model, feature_row.iloc[0], feature_cols, label_encoder.classes_)

    top_concepts = _top_concepts(feature_row.iloc[0], concept_names, top_k=top_k_concepts)
    image_outputs = _write_visual_outputs(
        image_path=image_path,
        image_id=image_id,
        output_path=output_path,
        diagnosis=_diagnosis_label(pred_label),
        top_concepts=top_concepts,
        concept_model_dir=concept_model_dir,
        concept_names=concept_names,
        image_size=image_size,
        spatial_concept_salience=spatial_concept_salience,
    )
    combined_path = output_path / f"{image_id}_external_ss_virulex_explanation.png"
    _save_external_combined_figure(
        output_path=combined_path,
        image_id=image_id,
        diagnosis=_diagnosis_label(pred_label),
        predicted_label=str(pred_label),
        probability_positive=proba_positive,
        rule_path=rule_path,
        feature_types=_rule_feature_types(rule_path),
        heatmap_path=Path(image_outputs["ss_virulex_heatmap_path"]),
        top_concepts=top_concepts,
    )

    result = {
        "image_id": image_id,
        "image_path": str(image_path),
        "model": "reconstructed_ss_virulex_fused_decision_tree",
        "true_label_required": False,
        "predicted_label": _normal_label(pred_label),
        "predicted_diagnosis": _diagnosis_label(pred_label),
        "probability_malignant": proba_positive,
        "top_concepts": [{"concept": name, "score": score} for name, score in top_concepts],
        "readable_rule_path": rule_path,
        "feature_types_in_rule": _rule_feature_types(rule_path),
        **image_outputs,
        "combined_explanation_path": str(combined_path),
        "note": "Research output only; not a clinical diagnosis.",
    }
    (output_path / "prediction_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame([_flatten_for_csv(result)]).to_csv(output_path / "prediction_summary.csv", index=False)
    return result


def _extract_feature_vector(image_path: Path, *, image_size: int) -> np.ndarray:
    tf, load_img, img_to_array, preprocess_input = _import_tensorflow_dependencies()
    feature_model = _build_feature_model(
        tf=tf,
        model_path=None,
        feature_layer_name=None,
        image_size=(image_size, image_size),
        mobilenet_weights="imagenet",
    )
    features = _predict_image_features(
        feature_model,
        [str(image_path)],
        load_img=load_img,
        img_to_array=img_to_array,
        preprocess_input=preprocess_input,
        image_size=(image_size, image_size),
        batch_size=1,
    )
    result = features.astype("float32")
    del feature_model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def _build_external_feature_row(
    *,
    image_id: str,
    image_path: Path,
    feature_vector: np.ndarray,
    concept_model_dir: Path,
    concept_names: list[str],
) -> pd.DataFrame:
    stats = compute_statistical_features(feature_vector)
    concept_scores = _predict_concept_scores(feature_vector, concept_model_dir)
    row = pd.DataFrame(
        {
            "image_id": [image_id],
            "image_path": [str(image_path)],
            "true_label": [pd.NA],
            "split": ["external"],
            SVIS_PREDICTION_COLUMN: [pd.NA],
            MED_MICN_PREDICTION_COLUMN: [pd.NA],
        }
    )
    row = pd.concat([row, stats.reset_index(drop=True)], axis=1)
    for idx, concept in enumerate(concept_names):
        score = float(concept_scores[0, idx])
        row[concept_score_column(concept)] = score
        row[concept_label_column(concept)] = int(score >= 0.5)
    return row


def _predict_concept_scores(feature_vector: np.ndarray, concept_model_dir: Path) -> np.ndarray:
    import tensorflow as tf

    model = tf.keras.models.load_model(concept_model_dir / "ddi_concept_encoder.keras")
    with (concept_model_dir / "feature_scaler.pkl").open("rb") as handle:
        scaler = pickle.load(handle)
    x = scaler.transform(feature_vector).astype("float32")
    result = np.asarray(model.predict(x, verbose=0), dtype=float)
    del model
    tf.keras.backend.clear_session()
    gc.collect()
    return result


def _fit_reconstructed_fused_tree(
    selected: pd.DataFrame,
    feature_cols: list[str],
    *,
    random_seed: int,
) -> tuple[DecisionTreeClassifier, LabelEncoder]:
    train = selected[selected["split"].astype(str).str.lower().isin(["train", "training", "val", "valid", "validation"])]
    if train.empty:
        train = selected.dropna(subset=["true_label"])
    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(selected["true_label"].astype(str))
    y_train = y_all[train.index]
    x_train = train[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    model = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=4,
        random_state=random_seed,
    )
    model.fit(x_train, y_train)
    return model, label_encoder


def _write_visual_outputs(
    *,
    image_path: Path,
    image_id: str,
    output_path: Path,
    diagnosis: str,
    top_concepts: list[tuple[str, float]],
    concept_model_dir: Path,
    concept_names: list[str],
    image_size: int,
    spatial_concept_salience: bool,
) -> dict[str, str]:
    original, gray = _load_heatmap_image(str(image_path))
    sfmov = _image_stat_sfmov(gray)
    top_concept, top_score = top_concepts[0] if top_concepts else ("no_concept", 0.0)

    original_path = output_path / f"{image_id}_original.png"
    sfmov_path = output_path / f"{image_id}_sfmov.png"
    salience_path = output_path / f"{image_id}_{_safe_stem(top_concept)}_concept_salience.png"
    heatmap_path = output_path / f"{image_id}_ss_virulex_concept_aware.png"

    original.save(original_path)
    _save_overlay_pil(original, sfmov, sfmov_path, "SFMOV")
    concept_salience_path = ""
    if spatial_concept_salience and top_concept != "no_concept":
        try:
            salience_model = ConceptGradCAMSalience(
                model_dir=concept_model_dir,
                concept_names=concept_names,
                image_size=image_size,
            )
            concept_salience, spatial_score = salience_model.salience_for_image(image_path, top_concept)
            concept_aware = concept_salience_weighted_sfmov(sfmov, concept_salience, spatial_score)
            _save_overlay_pil(original, concept_salience, salience_path, f"{top_concept} salience")
            concept_salience_path = str(salience_path)
        except Exception:
            concept_aware = _concept_aware_map(sfmov, gray, top_score)
    else:
        concept_aware = _concept_aware_map(sfmov, gray, top_score)
    _save_overlay_pil(original, concept_aware, heatmap_path, f"Predicted diagnosis: {diagnosis}")
    return {
        "original_image_path": str(original_path),
        "sfmov_heatmap_path": str(sfmov_path),
        "concept_salience_path": concept_salience_path,
        "ss_virulex_heatmap_path": str(heatmap_path),
    }


def _save_external_combined_figure(
    *,
    output_path: Path,
    image_id: str,
    diagnosis: str,
    predicted_label: str,
    probability_positive: float | None,
    rule_path: str,
    feature_types: str,
    heatmap_path: Path,
    top_concepts: list[tuple[str, float]],
) -> None:
    width, height = 5400, 1800
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = _font(72, bold=True)
    section_font = _font(42, bold=True)
    body_font = _font(34)
    small_font = _font(28)
    blue = "#0B2E78"
    text_color = "#18212F"

    title = f"SS-VIRULEX External Research Prediction: {image_id}"
    _center_text(draw, title, (0, 80, width, 170), title_font, blue)

    left_box = (120, 310, 1780, 1560)
    heat_box = (1980, 310, 3380, 1560)
    score_box = (3620, 310, 5260, 1560)
    _center_text(draw, "Prediction + Readable Rule", (left_box[0], 210, left_box[2], 285), section_font, blue)
    _center_text(draw, "Concept-Annotated Heatmap", (heat_box[0], 210, heat_box[2], 285), section_font, blue)
    _center_text(draw, "Named Concept Scores", (score_box[0], 210, score_box[2], 285), section_font, blue)

    draw.rectangle(left_box, fill="#F8FAFC", outline="#D4DAE2", width=4)
    probability = "not available" if probability_positive is None else f"{probability_positive:.3f}"
    text = (
        f"Image ID: {image_id}\n"
        "True label: not provided\n"
        f"Predicted diagnosis: {diagnosis}\n"
        f"Predicted label: {predicted_label}\n"
        f"Probability malignant: {probability}\n"
        "Model: reconstructed SS-VIRULEX fused decision tree\n"
        f"Feature types in rule: {feature_types}\n\n"
        "Readable fused decision-tree rule path:\n"
        f"{_wrap_rule(rule_path, width=52, max_lines=13)}"
    )
    _draw_multiline(draw, text, (left_box[0] + 70, left_box[1] + 80), body_font, text_color, line_gap=12)

    with Image.open(heatmap_path) as image:
        heatmap = image.convert("RGB")
    heatmap = _fit_image_to_box(heatmap, heat_box)
    hx = heat_box[0] + ((heat_box[2] - heat_box[0]) - heatmap.width) // 2
    hy = heat_box[1] + ((heat_box[3] - heat_box[1]) - heatmap.height) // 2
    canvas.paste(heatmap, (hx, hy))

    if not top_concepts:
        _center_text(draw, "No concept scores recorded.", score_box, body_font, text_color)
    else:
        _draw_score_bars(draw, score_box, top_concepts[:6], small_font, text_color)
    canvas.save(output_path)


def _selected_feature_columns(selected: pd.DataFrame) -> list[str]:
    excluded = set(BASE_COLUMNS + ["split", SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN, "true_label"])
    return [col for col in selected.columns if col not in excluded]


def _save_overlay_pil(original: Image.Image, heatmap: np.ndarray, output_path: Path, title: str, alpha: float = 0.50) -> None:
    base = original.convert("RGB")
    color = _colorize_heatmap(heatmap).resize(base.size, Image.Resampling.BILINEAR)
    blended = Image.blend(base, color, alpha=alpha)
    title_h = 52
    canvas = Image.new("RGB", (base.width, base.height + title_h), "white")
    canvas.paste(blended, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    _center_text(draw, title, (0, 0, canvas.width, title_h), _font_that_fits(draw, title, canvas.width - 10, preferred_size=20), "#000000")
    canvas.save(output_path)


def _fit_image_to_box(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    box_w = box[2] - box[0]
    box_h = box[3] - box[1]
    scale = min(box_w / image.width, box_h / image.height)
    new_size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _colorize_heatmap(heatmap: np.ndarray) -> Image.Image:
    arr = np.asarray(heatmap, dtype=float)
    arr = arr - np.nanmin(arr)
    max_value = np.nanmax(arr)
    if not np.isfinite(max_value) or max_value <= 1e-12:
        arr = np.zeros_like(arr)
    else:
        arr = arr / max_value
    arr = np.clip(arr, 0.0, 1.0)
    red = np.clip(1.5 - np.abs(4.0 * arr - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * arr - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * arr - 1.0), 0.0, 1.0)
    rgb = np.stack([red, green, blue], axis=-1)
    return Image.fromarray((rgb * 255).astype("uint8"), mode="RGB")


def _draw_score_bars(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    top_concepts: list[tuple[str, float]],
    font: ImageFont.ImageFont,
    text_color: str,
) -> None:
    left, top, right, bottom = box
    label_w = 470
    bar_left = left + label_w
    bar_right = right - 160
    row_h = 160
    gap = 28
    colors = ["#4C78A8", "#72B7B2", "#F58518", "#54A24B", "#E45756", "#B279A2"]
    start_y = top + 70
    for idx, (name, score) in enumerate(top_concepts):
        y = start_y + idx * (row_h + gap)
        label = "\n".join(textwrap.wrap(name, width=22))
        _draw_multiline(draw, label, (left, y + 28), font, text_color, line_gap=4)
        value = float(np.clip(score, 0.0, 1.0))
        bar_w = int((bar_right - bar_left) * value)
        draw.rectangle((bar_left, y + 20, bar_right, y + 95), fill="#F2F5F8", outline="#D4DAE2", width=2)
        draw.rectangle((bar_left, y + 20, bar_left + bar_w, y + 95), fill=colors[idx % len(colors)], outline="#2F3A45", width=2)
        draw.text((bar_right + 25, y + 38), f"{score:.3f}", fill=text_color, font=font)


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _font_that_fits(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    *,
    preferred_size: int,
    min_size: int = 9,
    bold: bool = False,
) -> ImageFont.ImageFont:
    for size in range(preferred_size, min_size - 1, -1):
        font = _font(size, bold=bold)
        bbox = draw.textbbox((0, 0), text, font=font)
        if bbox[2] - bbox[0] <= max_width:
            return font
    return _font(min_size, bold=bold)


def _center_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    box: tuple[int, int, int, int],
    font: ImageFont.ImageFont,
    fill: str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = box[0] + ((box[2] - box[0]) - text_w) / 2
    y = box[1] + ((box[3] - box[1]) - text_h) / 2
    draw.text((x, y), text, fill=fill, font=font)


def _draw_multiline(
    draw: ImageDraw.ImageDraw,
    text: str,
    xy: tuple[int, int],
    font: ImageFont.ImageFont,
    fill: str,
    *,
    line_gap: int,
) -> None:
    x, y = xy
    for line in text.splitlines():
        draw.text((x, y), line, fill=fill, font=font)
        bbox = draw.textbbox((x, y), line or " ", font=font)
        y += (bbox[3] - bbox[1]) + line_gap


def _positive_probability(model: DecisionTreeClassifier, x: pd.DataFrame) -> float | None:
    proba = model.predict_proba(x)
    if proba.ndim == 2 and proba.shape[1] > 1:
        return float(proba[0, 1])
    return None


def _load_concept_names(model_dir: Path) -> list[str]:
    manifest_path = model_dir / "ddi_concept_encoder_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        names = manifest.get("concept_names")
        if isinstance(names, list) and names:
            return [str(name) for name in names]
    return list(DEFAULT_DERMATOLOGY_CONCEPTS)


def _top_concepts(row: pd.Series, concept_names: list[str], *, top_k: int) -> list[tuple[str, float]]:
    scores = []
    for concept in concept_names:
        column = concept_score_column(concept)
        if column in row and pd.notna(row[column]):
            scores.append((concept, float(row[column])))
    return sorted(scores, key=lambda item: item[1], reverse=True)[:top_k]


def _normal_label(value: object) -> str:
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return str(int(number)) if np.isfinite(number) and number.is_integer() else text


def _wrap_rule(rule: str, *, width: int, max_lines: int) -> str:
    normalized = rule.replace(" THEN ", "\nTHEN ").replace(" AND ", "\nAND ").replace(" and ", "\nAND ")
    lines: list[str] = []
    for line in normalized.splitlines():
        lines.extend(textwrap.wrap(line, width=width) or [""])
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + ["..."]
    return "\n".join(lines)


def _safe_stem(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value).strip("_") or "concept"


def _flatten_for_csv(result: dict[str, object]) -> dict[str, object]:
    flat = result.copy()
    flat["top_concepts"] = json.dumps(flat.get("top_concepts", []))
    return flat


if __name__ == "__main__":
    main()
