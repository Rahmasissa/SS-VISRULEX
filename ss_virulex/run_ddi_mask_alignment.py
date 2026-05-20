"""Evaluate DDI SS-VIRULEX heatmaps against lesion masks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ss_virulex.config import DEFAULT_DERMATOLOGY_CONCEPTS, ddi_layout_for_run
from ss_virulex.ddi_mask_alignment import (
    DEFAULT_METHODS,
    DEFAULT_THRESHOLD_GRID,
    DDIMaskAlignmentConfig,
    evaluate_ddi_mask_alignment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SS-VIRULEX attribution maps against DDI-compatible lesion masks."
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default=None, help="Structured DDI run name. Defaults to outputs/ss_virulex_ddi/LATEST_RUN.txt.")
    parser.add_argument(
        "--heatmap-manifest-csv",
        type=Path,
    )
    parser.add_argument("--metadata-csv", type=Path)
    parser.add_argument(
        "--mask-root",
        type=Path,
        help="Folder containing DDI-compatible masks, e.g. the FEDD/sDDI ddi_labels folder.",
    )
    parser.add_argument(
        "--mask-manifest-csv",
        type=Path,
        help="Optional CSV with image_id/DDI_file/image_path and mask_path columns.",
    )
    parser.add_argument(
        "--concept-model-dir",
        type=Path,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--concepts",
        default="",
        help="Comma-separated concept names. Defaults to the configured DDI/SkinCon concepts.",
    )
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated subset of: sfmov, concept_salience, ss_virulex_concept_aware.",
    )
    parser.add_argument(
        "--positive-mask-values",
        default="1,255",
        help="Comma-separated pixel/label values treated as lesion. Use 'nonzero' for every nonzero label.",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--threshold-grid",
        default=",".join(str(value) for value in DEFAULT_THRESHOLD_GRID),
        help="Comma-separated thresholds used for best-IoU sweep.",
    )
    parser.add_argument("--no-overlays", dest="save_overlays", action="store_false")
    parser.set_defaults(save_overlays=True)
    parser.add_argument("--no-numeric-maps", dest="save_numeric_maps", action="store_false")
    parser.set_defaults(save_numeric_maps=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    layout = ddi_layout_for_run(args.outputs_dir, args.run_name)
    heatmap_manifest_csv = args.heatmap_manifest_csv or layout.heatmaps / "heatmap_cases_ddi.csv"
    metadata_csv = args.metadata_csv or layout.dataset / "ddi_metadata.csv"
    concept_model_dir = args.concept_model_dir or layout.concept_model
    output_dir = args.output_dir or layout.lesion_mask_alignment
    result = evaluate_ddi_mask_alignment(
        DDIMaskAlignmentConfig(
            heatmap_manifest_csv=heatmap_manifest_csv,
            metadata_csv=metadata_csv,
            mask_root=args.mask_root,
            mask_manifest_csv=args.mask_manifest_csv,
            concept_model_dir=concept_model_dir,
            output_dir=output_dir,
            concept_names=tuple(_parse_concepts(args.concepts)),
            image_size=args.image_size,
            positive_mask_values=_parse_positive_values(args.positive_mask_values),
            methods=tuple(_parse_methods(args.methods)),
            threshold=args.threshold,
            threshold_grid=tuple(_parse_thresholds(args.threshold_grid)),
            save_overlays=args.save_overlays,
            save_numeric_maps=args.save_numeric_maps,
        )
    )
    print("DDI lesion-mask alignment outputs:")
    for key, value in result.items():
        if key == "summary":
            continue
        print(f"  {key}: {value}")
    summary = result.get("summary")
    if getattr(summary, "empty", True) is False:
        print("\nSummary:")
        print(summary.to_string(index=False))


def _parse_concepts(raw: str) -> list[str]:
    if not raw.strip():
        return list(DEFAULT_DERMATOLOGY_CONCEPTS)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_methods(raw: str) -> list[str]:
    methods = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = sorted(set(methods) - set(DEFAULT_METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Valid methods are: {', '.join(DEFAULT_METHODS)}")
    return methods


def _parse_positive_values(raw: str) -> tuple[int, ...] | None:
    value = raw.strip().lower()
    if value in {"nonzero", "any", "all"}:
        return None
    parsed = []
    for item in raw.split(","):
        item = item.strip()
        if item:
            parsed.append(int(float(item)))
    if not parsed:
        raise ValueError("--positive-mask-values must be a comma-separated list or 'nonzero'.")
    return tuple(parsed)


def _parse_thresholds(raw: str) -> list[float]:
    thresholds = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not thresholds:
        raise ValueError("--threshold-grid must contain at least one threshold.")
    return thresholds


if __name__ == "__main__":
    main()
