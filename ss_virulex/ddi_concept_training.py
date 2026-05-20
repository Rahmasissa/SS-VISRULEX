"""Train a DDI concept encoder from real SkinCon concept labels."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_DERMATOLOGY_CONCEPTS, mobilenet_v2_no_top_weights_arg
from .schemas import MED_MICN_PREDICTION_COLUMN, concept_label_column, concept_score_column, normalize_image_path


@dataclass(frozen=True)
class DDIConceptTrainingConfig:
    metadata_csv: Path
    concept_label_csv: Path
    learned_concept_csv: Path = Path("outputs/med_micn_baseline/ddi_concept_outputs.csv")
    model_dir: Path = Path("outputs/med_micn_baseline/ddi_concept_model")
    embedding_dir: Path | None = None
    metrics_dir: Path | None = None
    concept_names: list[str] | None = None
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 30
    learning_rate: float = 1e-3
    validation_fraction: float = 0.15
    random_seed: int = 42


def train_ddi_concept_encoder(config: DDIConceptTrainingConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train a concept encoder and export continuous concept scores.

    The concept model is trained against real SkinCon concept labels.  The
    malignant/benign class label is not used to generate concept scores.
    """
    concept_names = list(config.concept_names or DEFAULT_DERMATOLOGY_CONCEPTS)
    config.model_dir.mkdir(parents=True, exist_ok=True)
    embedding_dir = config.embedding_dir or config.model_dir
    metrics_dir = config.metrics_dir or config.model_dir
    embedding_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    tf, load_img, img_to_array, preprocess_input = _import_tensorflow()
    _set_random_seed(tf, config.random_seed)

    labels = pd.read_csv(config.concept_label_csv, dtype={"image_id": str})
    metadata = pd.read_csv(config.metadata_csv, dtype={"image_id": str})
    labels = labels.merge(metadata[["image_id", "split"]], on="image_id", how="left", suffixes=("", "_metadata"))
    if "split_metadata" in labels.columns:
        labels["split"] = labels["split"].combine_first(labels["split_metadata"])
        labels = labels.drop(columns=["split_metadata"])

    missing = [concept_label_column(name) for name in concept_names if concept_label_column(name) not in labels.columns]
    if missing:
        raise ValueError(f"Missing DDI concept label columns: {missing}")
    target_cols = [concept_label_column(name) for name in concept_names]
    if labels[target_cols].isna().any().any():
        raise ValueError("DDI concept labels contain missing values; cannot train concept encoder safely.")

    features = _extract_or_load_mobilenet_features(
        labels=labels,
        config=config,
        tf=tf,
        load_img=load_img,
        img_to_array=img_to_array,
        preprocess_input=preprocess_input,
    )
    y_concepts = labels[target_cols].astype("float32").to_numpy()
    splits = labels["split"].astype(str).to_numpy()
    train_idx = np.where(splits == "train")[0]
    test_idx = np.where(splits == "test")[0]
    if len(train_idx) == 0 or len(test_idx) == 0:
        stratify = labels["true_label"].astype(int).to_numpy() if "true_label" in labels.columns else None
        train_idx, test_idx = train_test_split(
            np.arange(len(labels)),
            test_size=0.2,
            random_state=config.random_seed,
            stratify=stratify,
        )

    stratify_train = labels["true_label"].astype(int).to_numpy()[train_idx] if "true_label" in labels.columns else None
    train_core_idx, val_idx = train_test_split(
        train_idx,
        test_size=config.validation_fraction,
        random_state=config.random_seed,
        stratify=stratify_train,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_core_idx]).astype("float32")
    x_val = scaler.transform(features[val_idx]).astype("float32")
    x_all = scaler.transform(features).astype("float32")

    model = _build_concept_model(
        tf=tf,
        input_dim=x_train.shape[1],
        concept_count=len(concept_names),
        learning_rate=config.learning_rate,
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        x_train,
        y_concepts[train_core_idx],
        validation_data=(x_val, y_concepts[val_idx]),
        epochs=config.epochs,
        batch_size=config.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    concept_scores = model.predict(x_all, batch_size=config.batch_size, verbose=0)
    output = _build_concept_output(labels, concept_names, concept_scores)
    config.learned_concept_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(config.learned_concept_csv, index=False)

    metrics = _concept_metrics(labels, concept_names, test_idx, concept_scores[test_idx])
    metrics.to_csv(metrics_dir / "ddi_concept_encoder_metrics.csv", index=False)
    pd.DataFrame(history.history).to_csv(metrics_dir / "training_history.csv", index=False)
    model.save(config.model_dir / "ddi_concept_encoder.keras")
    with (config.model_dir / "feature_scaler.pkl").open("wb") as handle:
        pickle.dump(scaler, handle)

    manifest = {
        "method": "ddi_real_concept_encoder",
        "concept_label_source": str(config.concept_label_csv),
        "concept_score_generation": "MobileNetV2 image features -> supervised concept probability head",
        "class_labels_used_for_concept_scores": False,
        "random_or_proxy_scores": False,
        "concept_names": concept_names,
        "train_rows": int(len(train_core_idx)),
        "validation_rows": int(len(val_idx)),
        "test_rows": int(len(test_idx)),
        "epochs_requested": int(config.epochs),
        "epochs_ran": int(len(history.history.get("loss", []))),
    }
    (config.model_dir / "ddi_concept_encoder_manifest.json").write_text(json.dumps(manifest, indent=2))
    return output, metrics


def _extract_or_load_mobilenet_features(
    labels: pd.DataFrame,
    config: DDIConceptTrainingConfig,
    tf,
    load_img,
    img_to_array,
    preprocess_input,
) -> np.ndarray:
    embedding_dir = config.embedding_dir or config.model_dir
    embedding_dir.mkdir(parents=True, exist_ok=True)
    cache_path = embedding_dir / "mobilenet_features.npy"
    index_path = embedding_dir / "mobilenet_features_index.csv"
    image_ids = labels["image_id"].astype(str).tolist()
    if cache_path.exists() and index_path.exists():
        cached_ids = pd.read_csv(index_path, dtype={"image_id": str})["image_id"].astype(str).tolist()
        if cached_ids == image_ids:
            return np.load(cache_path)

    feature_model = tf.keras.applications.MobileNetV2(
        input_shape=(config.image_size, config.image_size, 3),
        include_top=False,
        weights=mobilenet_v2_no_top_weights_arg("imagenet"),
        pooling="avg",
    )
    batches: list[np.ndarray] = []
    batch: list[np.ndarray] = []
    for image_path in labels["image_path"].map(normalize_image_path):
        image = load_img(image_path, target_size=(config.image_size, config.image_size), color_mode="rgb")
        batch.append(img_to_array(image))
        if len(batch) == config.batch_size:
            batches.append(feature_model.predict(preprocess_input(np.asarray(batch)), verbose=0))
            batch = []
    if batch:
        batches.append(feature_model.predict(preprocess_input(np.asarray(batch)), verbose=0))
    features = np.concatenate(batches, axis=0).astype("float32")
    np.save(cache_path, features)
    pd.DataFrame({"image_id": image_ids}).to_csv(index_path, index=False)
    return features


def _build_concept_model(tf, input_dim: int, concept_count: int, learning_rate: float):
    inputs = tf.keras.Input(shape=(input_dim,), name="image_features")
    x = tf.keras.layers.Dense(256, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    outputs = tf.keras.layers.Dense(concept_count, activation="sigmoid", name="concept_scores")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["binary_accuracy"],
    )
    return model


def _build_concept_output(labels: pd.DataFrame, concept_names: list[str], concept_scores: np.ndarray) -> pd.DataFrame:
    result = labels[["image_id", "image_path", "true_label", "split"]].copy()
    result[MED_MICN_PREDICTION_COLUMN] = pd.NA
    for idx, concept in enumerate(concept_names):
        result[concept_score_column(concept)] = concept_scores[:, idx].astype(float)
        result[concept_label_column(concept)] = (concept_scores[:, idx] >= 0.5).astype(int)
    result["concept_heatmap_path"] = pd.NA
    result["neural_symbolic_rule"] = pd.NA

    ordered = ["image_id", "image_path", "true_label", MED_MICN_PREDICTION_COLUMN]
    for concept in concept_names:
        ordered.extend([concept_score_column(concept), concept_label_column(concept)])
    ordered.extend(["concept_heatmap_path", "neural_symbolic_rule", "split"])
    return result[ordered]


def _concept_metrics(
    labels: pd.DataFrame,
    concept_names: list[str],
    test_idx: np.ndarray,
    concept_scores: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx, concept in enumerate(concept_names):
        y_true = labels[concept_label_column(concept)].astype(int).to_numpy()[test_idx]
        y_score = concept_scores[:, idx]
        y_pred = (y_score >= 0.5).astype(int)
        rows.append(
            {
                "target": concept,
                "accuracy": accuracy_score(y_true, y_pred),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "auc": _safe_auc(y_true, y_score),
                "label_source": "real SkinCon/DDI concept label",
            }
        )
    return pd.DataFrame(rows)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return None


def _set_random_seed(tf, seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _import_tensorflow():
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
        from tensorflow.keras.preprocessing.image import img_to_array, load_img
    except Exception as exc:
        raise ImportError("DDI concept encoder training requires tensorflow/keras.") from exc
    return tf, load_img, img_to_array, preprocess_input
