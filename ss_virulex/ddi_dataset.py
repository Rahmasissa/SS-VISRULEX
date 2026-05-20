"""DDI dataset preparation and concept export for SS-VIRULEX.

DDI is the clean real-concept-supervision path for SS-VIRULEX in this workspace:
the local Med-MICN folder contains both images and SkinCon concept labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import DEFAULT_DERMATOLOGY_CONCEPTS
from .schemas import (
    MED_MICN_PREDICTION_COLUMN,
    concept_label_column,
    concept_score_column,
    normalize_image_path,
)


DDI_IMAGE_ROOT = Path("/Users/samehissa/NeurIPS24-Med_MICN/dataset/images")
DDI_METADATA_FILENAME = "ddi_metadata_concept.csv"
DDI_CONCEPT_FILENAME = "image.csv"
DDI_DROP_COLUMN = "Do not consider this image"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class DDISummary:
    image_root: Path
    metadata_csv: Path
    concept_csv: Path
    metadata_rows: int
    concept_csv_rows: int
    merged_rows: int
    dropped_do_not_consider: int
    usable_rows: int
    class_counts: dict[str, int]
    split_counts: dict[str, dict[str, int]]
    concept_names: list[str]
    sample_paths: list[str]

    def print(self) -> None:
        print("DDI image root:", self.image_root)
        print("DDI metadata CSV:", self.metadata_csv)
        print("DDI concept CSV:", self.concept_csv)
        print("DDI metadata rows:", self.metadata_rows)
        print("DDI concept CSV rows:", self.concept_csv_rows)
        print("Rows after DDI_ID merge:", self.merged_rows)
        print("Rows dropped by 'Do not consider this image':", self.dropped_do_not_consider)
        print("Usable rows selected:", self.usable_rows)
        print("Class counts:", self.class_counts)
        print("Train/test split counts:")
        for class_name, counts in self.split_counts.items():
            print(f"  {class_name}: {counts}")
        print("Concepts:", ", ".join(self.concept_names))
        print("Sample image paths:")
        for path in self.sample_paths:
            print(f"  {path}")


def prepare_ddi_dataset(
    image_root: str | Path = DDI_IMAGE_ROOT,
    metadata_csv: str | Path | None = None,
    concept_csv: str | Path | None = None,
    metadata_output_csv: str | Path = "outputs/ss_virulex_fusion/ddi_metadata.csv",
    concept_names: Sequence[str] | None = None,
    test_fraction: float = 0.2,
    random_seed: int = 42,
    quick_debug_subset: bool = False,
    samples_per_class: int = 50,
    drop_do_not_consider: bool = True,
) -> tuple[pd.DataFrame, DDISummary]:
    """Build the metadata table that all DDI branches will share."""
    image_root = Path(image_root)
    metadata_csv = Path(metadata_csv) if metadata_csv else image_root / DDI_METADATA_FILENAME
    concept_csv = Path(concept_csv) if concept_csv else image_root / DDI_CONCEPT_FILENAME
    concept_names = list(concept_names or DEFAULT_DERMATOLOGY_CONCEPTS)

    merged, counts = load_merged_ddi_table(
        image_root=image_root,
        metadata_csv=metadata_csv,
        concept_csv=concept_csv,
        drop_do_not_consider=drop_do_not_consider,
    )
    _validate_concepts(merged, concept_names)

    selected = _select_ddi_rows(
        merged,
        quick_debug_subset=quick_debug_subset,
        samples_per_class=samples_per_class,
        random_seed=random_seed,
    )
    metadata = _build_ddi_metadata(selected, image_root)
    metadata = _assign_split(metadata, test_fraction=test_fraction, random_seed=random_seed)

    output_path = Path(metadata_output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output_path, index=False)

    split_counts = (
        metadata.groupby(["class_name", "split"]).size().unstack(fill_value=0).astype(int).to_dict(orient="index")
    )
    summary = DDISummary(
        image_root=image_root,
        metadata_csv=metadata_csv,
        concept_csv=concept_csv,
        metadata_rows=counts["metadata_rows"],
        concept_csv_rows=counts["concept_csv_rows"],
        merged_rows=counts["merged_rows"],
        dropped_do_not_consider=counts["dropped_do_not_consider"],
        usable_rows=len(metadata),
        class_counts=metadata["class_name"].value_counts().astype(int).to_dict(),
        split_counts={str(k): {str(sk): int(sv) for sk, sv in v.items()} for k, v in split_counts.items()},
        concept_names=concept_names,
        sample_paths=metadata["image_path"].head(5).tolist(),
    )
    return metadata, summary


def export_ddi_concept_outputs(
    ddi_metadata_csv: str | Path,
    output_csv: str | Path = "outputs/med_micn_baseline/ddi_concept_outputs.csv",
    image_root: str | Path = DDI_IMAGE_ROOT,
    source_metadata_csv: str | Path | None = None,
    source_concept_csv: str | Path | None = None,
    concept_names: Sequence[str] | None = None,
    drop_do_not_consider: bool = True,
    scores_from_labels: bool = True,
) -> pd.DataFrame:
    """Export DDI concept labels in the SS-VIRULEX Med-MICN schema.

    The local Med-MICN code does not persist continuous ``c_pred`` outputs by
    default.  For the first DDI run, the real binary SkinCon concept annotations
    are exported as labels and, optionally, as 0/1 score columns so ZFMIS and
    rules can consume the same schema.
    """
    image_root = Path(image_root)
    source_metadata_csv = Path(source_metadata_csv) if source_metadata_csv else image_root / DDI_METADATA_FILENAME
    source_concept_csv = Path(source_concept_csv) if source_concept_csv else image_root / DDI_CONCEPT_FILENAME
    concept_names = list(concept_names or DEFAULT_DERMATOLOGY_CONCEPTS)

    metadata = pd.read_csv(ddi_metadata_csv, dtype={"image_id": str})
    merged, _ = load_merged_ddi_table(
        image_root=image_root,
        metadata_csv=source_metadata_csv,
        concept_csv=source_concept_csv,
        drop_do_not_consider=drop_do_not_consider,
    )
    _validate_concepts(merged, concept_names)

    merged = merged.copy()
    merged["image_id"] = merged["DDI_file"].astype(str).map(_ddi_image_id)
    concept_lookup = merged.set_index("image_id", drop=False)

    missing = sorted(set(metadata["image_id"].astype(str)) - set(concept_lookup.index.astype(str)))
    if missing:
        raise ValueError(f"{len(missing)} DDI metadata rows are missing concept labels, e.g. {missing[:5]}")

    result = metadata[["image_id", "image_path", "true_label", "split"]].copy()
    result[MED_MICN_PREDICTION_COLUMN] = pd.NA

    ordered_source = concept_lookup.loc[result["image_id"].astype(str).tolist()]
    for concept in concept_names:
        labels = pd.to_numeric(ordered_source[concept], errors="coerce").fillna(0).astype(int).to_numpy()
        result[concept_score_column(concept)] = labels.astype(float) if scores_from_labels else pd.NA
        result[concept_label_column(concept)] = labels

    result["concept_heatmap_path"] = pd.NA
    result["neural_symbolic_rule"] = pd.NA

    ordered = ["image_id", "image_path", "true_label", MED_MICN_PREDICTION_COLUMN]
    for concept in concept_names:
        ordered.extend([concept_score_column(concept), concept_label_column(concept)])
    ordered.extend(["concept_heatmap_path", "neural_symbolic_rule", "split"])
    result = result[ordered]

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def load_merged_ddi_table(
    image_root: str | Path = DDI_IMAGE_ROOT,
    metadata_csv: str | Path | None = None,
    concept_csv: str | Path | None = None,
    drop_do_not_consider: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load and merge DDI metadata with SkinCon concepts."""
    image_root = Path(image_root)
    metadata_csv = Path(metadata_csv) if metadata_csv else image_root / DDI_METADATA_FILENAME
    concept_csv = Path(concept_csv) if concept_csv else image_root / DDI_CONCEPT_FILENAME
    if not image_root.exists():
        raise FileNotFoundError(f"DDI image root not found: {image_root}")
    if not metadata_csv.exists():
        raise FileNotFoundError(f"DDI metadata CSV not found: {metadata_csv}")
    if not concept_csv.exists():
        raise FileNotFoundError(f"DDI concept CSV not found: {concept_csv}")

    metadata = pd.read_csv(metadata_csv)
    concepts = pd.read_csv(concept_csv)
    if "DDI_ID" not in concepts.columns:
        if "Unnamed: 0" not in concepts.columns:
            raise ValueError("DDI concept CSV must contain either DDI_ID or Unnamed: 0.")
        concepts["DDI_ID"] = concepts["Unnamed: 0"] + 1

    merged = metadata.merge(concepts, on="DDI_ID", how="inner", suffixes=("", "_concept"))
    merged["_image_path"] = [image_root / str(name) for name in merged["DDI_file"]]
    merged = merged[merged["_image_path"].map(lambda path: path.exists() and path.suffix.lower() in IMAGE_EXTENSIONS)]
    merged = merged.reset_index(drop=True)
    merged_rows = len(merged)

    dropped = 0
    if drop_do_not_consider and DDI_DROP_COLUMN in merged.columns:
        drop_mask = pd.to_numeric(merged[DDI_DROP_COLUMN], errors="coerce").fillna(0).astype(int) == 1
        dropped = int(drop_mask.sum())
        merged = merged.loc[~drop_mask].reset_index(drop=True)

    counts = {
        "metadata_rows": int(len(metadata)),
        "concept_csv_rows": int(len(concepts)),
        "merged_rows": int(merged_rows),
        "dropped_do_not_consider": int(dropped),
    }
    return merged, counts


def available_ddi_concepts(concept_csv: str | Path | None = None, image_root: str | Path = DDI_IMAGE_ROOT) -> list[str]:
    """Return available SkinCon concept columns."""
    image_root = Path(image_root)
    concept_csv = Path(concept_csv) if concept_csv else image_root / DDI_CONCEPT_FILENAME
    df = pd.read_csv(concept_csv)
    excluded = {"Unnamed: 0", "ImageID", "DDI_ID", DDI_DROP_COLUMN}
    return [col for col in df.columns if col not in excluded]


def _validate_concepts(df: pd.DataFrame, concept_names: Sequence[str]) -> None:
    missing = [concept for concept in concept_names if concept not in df.columns]
    if missing:
        raise ValueError(f"Requested DDI concepts are missing from the merged table: {missing}")


def _select_ddi_rows(
    df: pd.DataFrame,
    quick_debug_subset: bool,
    samples_per_class: int,
    random_seed: int,
) -> pd.DataFrame:
    if not quick_debug_subset:
        return df.sort_values("DDI_file").reset_index(drop=True)

    rng = np.random.default_rng(random_seed)
    selected_frames: list[pd.DataFrame] = []
    for _, group in df.groupby(_malignant_to_label(df["malignant"])):
        take = min(samples_per_class, len(group))
        positions = rng.choice(group.index.to_numpy(), size=take, replace=False)
        selected_frames.append(group.loc[positions])
    return pd.concat(selected_frames, ignore_index=True).sort_values("DDI_file").reset_index(drop=True)


def _build_ddi_metadata(df: pd.DataFrame, image_root: Path) -> pd.DataFrame:
    labels = _malignant_to_label(df["malignant"])
    result = pd.DataFrame()
    result["image_id"] = df["DDI_file"].astype(str).map(_ddi_image_id)
    result["image_path"] = [normalize_image_path((image_root / str(name)).resolve()) for name in df["DDI_file"]]
    result["class_name"] = np.where(labels == 1, "Malignant", "Benign")
    result["true_label"] = labels
    result["label"] = labels
    result["DDI_ID"] = df["DDI_ID"].astype(int)
    result["DDI_file"] = df["DDI_file"].astype(str)
    if "disease" in df.columns:
        result["disease"] = df["disease"].astype(str)
    if "skin_tone" in df.columns:
        result["skin_tone"] = df["skin_tone"]
    return result


def _assign_split(metadata: pd.DataFrame, test_fraction: float, random_seed: int) -> pd.DataFrame:
    result = metadata.copy()
    y = result["true_label"].astype(int).to_numpy()
    stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2 else None
    train_idx, test_idx = train_test_split(
        result.index,
        test_size=test_fraction,
        random_state=random_seed,
        stratify=stratify,
    )
    result["split"] = "train"
    result.loc[test_idx, "split"] = "test"
    return result.sort_values(["split", "class_name", "image_id"]).reset_index(drop=True)


def _ddi_image_id(file_name: object) -> str:
    return f"ddi_{Path(str(file_name)).stem}"


def _malignant_to_label(values: pd.Series) -> np.ndarray:
    if values.dtype == bool:
        return values.astype(int).to_numpy()
    lowered = values.astype(str).str.lower().str.strip()
    return lowered.map({"true": 1, "false": 0, "1": 1, "0": 0}).fillna(values).astype(int).to_numpy()
