"""Run RuleFit with imodels.

This module is designed for the separate Python 3.10 environment:

    .venv310-rulefit/bin/python -m ss_virulex.run_rulefit_imodels ...

It avoids the unavailable legacy ``sklearn-rulefit`` package and uses
``imodels.RuleFitClassifier`` instead.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .schemas import BASE_COLUMNS, MED_MICN_PREDICTION_COLUMN, SVIS_PREDICTION_COLUMN


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run imodels RuleFit on selected SS-VIRULEX features.")
    parser.add_argument("--selected-features-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rules-dir", type=Path)
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--importance-dir", type=Path)
    parser.add_argument("--output-suffix", default="ddi")
    parser.add_argument("--label-column", default="true_label")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--tree-size", type=int, default=4)
    parser.add_argument("--max-rules", type=int, default=100)
    parser.add_argument("--no-linear", dest="include_linear", action="store_false")
    parser.set_defaults(include_linear=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_imodels_rulefit(
        selected_features_csv=args.selected_features_csv,
        output_dir=args.output_dir,
        rules_dir=args.rules_dir,
        metrics_dir=args.metrics_dir,
        predictions_dir=args.predictions_dir,
        importance_dir=args.importance_dir,
        output_suffix=args.output_suffix,
        label_column=args.label_column,
        random_state=args.random_seed,
        n_estimators=args.n_estimators,
        tree_size=args.tree_size,
        max_rules=args.max_rules,
        include_linear=args.include_linear,
    )
    print("RuleFit outputs:")
    for key, value in result.items():
        if key != "metrics":
            print(f"  {key}: {value}")
    print("RuleFit metrics:")
    print(result["metrics"].to_string(index=False))


def run_imodels_rulefit(
    selected_features_csv: str | Path,
    output_dir: str | Path,
    output_suffix: str = "ddi",
    label_column: str = "true_label",
    random_state: int = 42,
    n_estimators: int = 100,
    tree_size: int = 4,
    max_rules: int = 100,
    include_linear: bool = True,
    rules_dir: str | Path | None = None,
    metrics_dir: str | Path | None = None,
    predictions_dir: str | Path | None = None,
    importance_dir: str | Path | None = None,
) -> dict[str, object]:
    try:
        from imodels import RuleFitClassifier
    except Exception as exc:
        raise ImportError(
            "imodels is required for RuleFit. Run this module with .venv310-rulefit/bin/python."
        ) from exc

    df = pd.read_csv(selected_features_csv)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    rules_path = Path(rules_dir) if rules_dir is not None else output_path
    metrics_path = Path(metrics_dir) if metrics_dir is not None else output_path
    predictions_path = Path(predictions_dir) if predictions_dir is not None else output_path
    importance_path = Path(importance_dir) if importance_dir is not None else output_path
    for path in [rules_path, metrics_path, predictions_path, importance_path]:
        path.mkdir(parents=True, exist_ok=True)
    if label_column not in df.columns:
        raise ValueError(f"Missing label column: {label_column}")

    feature_cols = [
        col
        for col in df.columns
        if col not in set(BASE_COLUMNS + ["split", SVIS_PREDICTION_COLUMN, MED_MICN_PREDICTION_COLUMN])
    ]
    feature_cols = [col for col in feature_cols if col != label_column]
    if not feature_cols:
        raise ValueError("No features available for RuleFit.")

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[label_column].astype(str))
    train_idx, test_idx = _train_test_indices(df, y, random_state)

    model = RuleFitClassifier(
        n_estimators=n_estimators,
        tree_size=tree_size,
        max_rules=max_rules,
        include_linear=include_linear,
        random_state=random_state,
    )
    model.fit(X.loc[train_idx].to_numpy(), y[train_idx], feature_names=feature_cols)
    pred = model.predict(X.loc[test_idx].to_numpy()).astype(int)
    proba = _positive_probability(model, X.loc[test_idx].to_numpy())

    metrics = pd.DataFrame([_metrics_row("rulefit_imodels", y[test_idx], pred, proba)])
    rules = model._get_rules()
    rules = rules.copy()
    if "coef" in rules.columns:
        rules = rules[rules["coef"].abs() > 1e-12]
    if "importance" in rules.columns:
        rules = rules.sort_values("importance", ascending=False)

    rules_csv = rules_path / f"rulefit_rules_{output_suffix}.csv"
    rules_txt = rules_path / f"rulefit_rules_{output_suffix}.txt"
    metrics_csv = metrics_path / f"rulefit_metrics_{output_suffix}.csv"
    predictions_csv = predictions_path / f"rulefit_predictions_{output_suffix}.csv"
    importance_csv = importance_path / f"rulefit_feature_importance_{output_suffix}.csv"

    rules.to_csv(rules_csv, index=False)
    rules_txt.write_text(_format_rules_text(rules), encoding="utf-8")
    metrics_for_csv = metrics.copy()
    metrics_for_csv["confusion_matrix"] = metrics_for_csv["confusion_matrix"].map(json.dumps)
    metrics_for_csv.to_csv(metrics_csv, index=False)

    predictions = df.loc[test_idx, [col for col in BASE_COLUMNS if col in df.columns]].copy()
    predictions["true_label"] = label_encoder.inverse_transform(y[test_idx])
    predictions["predicted_label_rulefit"] = label_encoder.inverse_transform(pred)
    if proba is not None:
        predictions["probability_positive_rulefit"] = proba
    predictions.to_csv(predictions_csv, index=False)

    importance = _feature_importance_from_rules(rules, feature_cols)
    importance.to_csv(importance_csv, index=False)
    return {
        "rules_txt": rules_txt,
        "rules_csv": rules_csv,
        "metrics_csv": metrics_csv,
        "predictions_csv": predictions_csv,
        "importance_csv": importance_csv,
        "metrics": metrics,
    }


def _train_test_indices(df: pd.DataFrame, y: np.ndarray, random_state: int) -> tuple[pd.Index, pd.Index]:
    if "split" in df.columns:
        split = df["split"].astype(str).str.lower()
        train_idx = df.index[split.isin(["train", "training", "val", "valid", "validation"])]
        test_idx = df.index[split.isin(["test", "testing"])]
        if len(train_idx) and len(test_idx):
            return pd.Index(train_idx), pd.Index(test_idx)
    stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2 else None
    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=random_state, stratify=stratify)
    return pd.Index(train_idx), pd.Index(test_idx)


def _positive_probability(model, X_test: np.ndarray) -> np.ndarray | None:
    if not hasattr(model, "predict_proba"):
        return None
    try:
        proba = model.predict_proba(X_test)
    except Exception:
        return None
    if proba.ndim == 2 and proba.shape[1] > 1:
        return proba[:, 1]
    return None


def _metrics_row(model_name: str, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None) -> dict[str, object]:
    auc = None
    if proba is not None and len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, proba))
    return {
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "auc": auc,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def _format_rules_text(rules: pd.DataFrame, top_n: int = 75) -> str:
    if rules.empty:
        return "RuleFit produced no non-zero rules.\n"
    lines = ["Top imodels RuleFit rules:"]
    for _, row in rules.head(top_n).iterrows():
        rule = row.get("rule", "")
        coef = row.get("coef", 0.0)
        importance = row.get("importance", 0.0)
        rule_type = row.get("type", "rule")
        if rule_type == "linear":
            lines.append(f"{rule}: coef={coef:.6f}, importance={importance:.6f}")
        else:
            lines.append(f"IF {rule} THEN class_score += {coef:.6f}  # importance={importance:.6f}")
    return "\n".join(lines) + "\n"


def _feature_importance_from_rules(rules: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if rules.empty:
        return pd.DataFrame({"feature": feature_cols, "rulefit_importance": 0.0})
    rule_text = rules.get("rule", pd.Series("", index=rules.index)).astype(str)
    importance = pd.to_numeric(rules.get("importance", pd.Series(0.0, index=rules.index)), errors="coerce").fillna(0.0)
    for feature in feature_cols:
        mask = rule_text.str.contains(feature, regex=False)
        rows.append({"feature": feature, "rulefit_importance": float(importance.loc[mask].abs().sum())})
    return pd.DataFrame(rows).sort_values("rulefit_importance", ascending=False)


if __name__ == "__main__":
    main()
