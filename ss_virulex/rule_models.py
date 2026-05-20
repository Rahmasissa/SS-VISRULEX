"""Augmented rule modeling for SS-VIRULEX."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, _tree

from .schemas import BASE_COLUMNS, MED_MICN_PREDICTION_COLUMN, SVIS_PREDICTION_COLUMN


def train_augmented_rule_models(
    selected_features: str | Path | pd.DataFrame,
    output_dir: str | Path,
    label_column: str = "true_label",
    random_state: int = 42,
    decision_tree_params: dict | None = None,
    enable_rulefit: bool = True,
) -> dict[str, pd.DataFrame]:
    """Train Decision Tree and RuleFit on selected SS-VIRULEX features."""
    df = pd.read_csv(selected_features) if not isinstance(selected_features, pd.DataFrame) else selected_features.copy()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if label_column not in df.columns:
        raise ValueError(f"Missing label column '{label_column}' in selected feature table.")

    feature_cols = [
        col
        for col in df.columns
        if col not in set(BASE_COLUMNS + ["split", SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN])
    ]
    feature_cols = [col for col in feature_cols if col != label_column]
    if not feature_cols:
        raise ValueError("No selected features available for rule modeling.")

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[label_column].astype(str))

    train_idx, test_idx = _train_test_indices(df, y, random_state=random_state)
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    tree_params = {
        "criterion": "entropy",
        "max_depth": 10,
        "min_samples_split": 2,
        "min_samples_leaf": 4,
        "random_state": random_state,
    }
    if decision_tree_params:
        tree_params.update(decision_tree_params)
    dt = DecisionTreeClassifier(**tree_params)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)

    dt_rules = decision_tree_rules(dt, feature_cols, label_encoder.classes_)
    (output_path / "dt_rules.txt").write_text("\n".join(dt_rules) + "\n", encoding="utf-8")

    predictions = df.loc[test_idx, [col for col in BASE_COLUMNS if col in df.columns]].copy()
    predictions["true_label"] = label_encoder.inverse_transform(y_test)
    predictions["predicted_label_dt"] = label_encoder.inverse_transform(dt_pred)

    metrics = [_metrics_row("decision_tree", y_test, dt_pred)]
    importance = pd.DataFrame(
        {
            "feature": feature_cols,
            "decision_tree_importance": dt.feature_importances_,
        }
    ).sort_values("decision_tree_importance", ascending=False)

    rulefit_rules = ["RuleFit was not run."]
    if enable_rulefit:
        rf_result = _train_rulefit(X_train, y_train, X_test, y_test, feature_cols, label_encoder)
        rulefit_rules = rf_result["rules"]
        if rf_result["predictions"] is not None:
            predictions["predicted_label_rulefit"] = rf_result["predictions"]
        if rf_result["metrics"] is not None:
            metrics.append(rf_result["metrics"])
        if rf_result["importance"] is not None:
            importance = importance.merge(rf_result["importance"], on="feature", how="left")

    (output_path / "rulefit_rules.txt").write_text("\n".join(rulefit_rules) + "\n", encoding="utf-8")
    metrics_df = pd.DataFrame(metrics)
    predictions.to_csv(output_path / "predictions.csv", index=False)
    metrics_df.to_csv(output_path / "metrics.csv", index=False)
    importance.to_csv(output_path / "feature_importance.csv", index=False)
    return {"metrics": metrics_df, "predictions": predictions, "feature_importance": importance}


def _train_test_indices(df: pd.DataFrame, y: np.ndarray, random_state: int) -> tuple[pd.Index, pd.Index]:
    if "split" in df.columns:
        split = df["split"].astype(str).str.lower()
        train_idx = df.index[split.isin(["train", "training", "val", "valid", "validation"])]
        test_idx = df.index[split.isin(["test", "testing"])]
        if len(train_idx) > 0 and len(test_idx) > 0:
            return train_idx, test_idx

    stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2 else None
    train_idx, test_idx = train_test_split(
        df.index,
        test_size=0.2,
        random_state=random_state,
        stratify=stratify,
    )
    return pd.Index(train_idx), pd.Index(test_idx)


def _metrics_row(model_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }


def decision_tree_rules(
    classifier: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: Iterable[object],
) -> list[str]:
    """Extract readable IF-THEN rules from a trained tree."""
    tree = classifier.tree_
    class_labels = list(class_names)
    rules: list[str] = []

    def recurse(node: int, conditions: list[str]) -> None:
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            feature = feature_names[tree.feature[node]]
            threshold = tree.threshold[node]
            left_condition = _format_condition(feature, "<=", threshold)
            right_condition = _format_condition(feature, ">", threshold)
            recurse(tree.children_left[node], conditions + [left_condition])
            recurse(tree.children_right[node], conditions + [right_condition])
        else:
            predicted_idx = int(np.argmax(tree.value[node][0]))
            predicted_label = class_labels[predicted_idx]
            support = int(np.sum(tree.value[node][0]))
            condition_text = " AND ".join(conditions) if conditions else "TRUE"
            rules.append(f"IF {condition_text} THEN {predicted_label}  # support={support}")

    recurse(0, [])
    return rules


def _format_condition(feature: str, operator: str, threshold: float) -> str:
    if feature.startswith("concept_") and feature.endswith("_score") and 0.45 <= threshold <= 0.55:
        concept = feature[len("concept_") : -len("_score")]
        value = 0 if operator == "<=" else 1
        return f"{concept} = {value}"
    return f"{feature} {operator} {threshold:.4f}"


def _train_rulefit(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    feature_cols: list[str],
    label_encoder: LabelEncoder,
) -> dict[str, object]:
    try:
        from rulefit import RuleFit
    except Exception as exc:
        return {
            "rules": [f"RuleFit unavailable: {exc}"],
            "predictions": None,
            "metrics": None,
            "importance": None,
        }

    rf = RuleFit(tree_size=3, sample_fract=0.7, max_rules=3000, random_state=42)
    rf.fit(X_train.values, y_train, feature_names=feature_cols)
    raw_pred = rf.predict(X_test.values)
    pred = np.rint(raw_pred).astype(int)
    pred = np.clip(pred, int(np.min(y_train)), int(np.max(y_train)))
    decoded_pred = label_encoder.inverse_transform(pred)

    rules_df = rf.get_rules()
    rules_df = rules_df[rules_df.coef != 0].sort_values("importance", ascending=False)
    rules_text = ["Top RuleFit rules:"]
    for _, row in rules_df.head(50).iterrows():
        rules_text.append(f"IF {row['rule']} THEN class_score += {row['coef']:.4f}  # importance={row['importance']:.4f}")

    importance = _rulefit_feature_importance(rules_df, feature_cols)
    return {
        "rules": rules_text,
        "predictions": decoded_pred,
        "metrics": _metrics_row("rulefit", y_test, pred),
        "importance": importance,
    }


def _rulefit_feature_importance(rules_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in feature_cols:
        mask = rules_df["rule"].astype(str).str.contains(feature, regex=False)
        rows.append(
            {
                "feature": feature,
                "rulefit_importance": float(rules_df.loc[mask, "importance"].abs().sum()) if "importance" in rules_df else 0.0,
            }
        )
    return pd.DataFrame(rows)
