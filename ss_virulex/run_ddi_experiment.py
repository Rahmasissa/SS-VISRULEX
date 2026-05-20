"""Run SS-VIRULEX on the DDI dermatology dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from ss_virulex.config import DEFAULT_DERMATOLOGY_CONCEPTS
from ss_virulex.ddi_dataset import DDI_IMAGE_ROOT, available_ddi_concepts
from ss_virulex.ddi_experiment import DDIExperimentConfig, run_ddi_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DDI SS-VIRULEX with real dermatology concepts.")
    parser.add_argument("--image-root", type=Path, default=DDI_IMAGE_ROOT)
    parser.add_argument("--metadata-csv", type=Path, help="Optional DDI metadata CSV. Defaults to image_root/ddi_metadata_concept.csv.")
    parser.add_argument("--concept-csv", type=Path, help="Optional SkinCon concept CSV. Defaults to image_root/image.csv.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name for the self-contained output run folder. Defaults to a timestamp such as ddi_YYYYMMDD_HHMMSS.",
    )
    parser.add_argument(
        "--concepts",
        default="",
        help="Comma-separated DDI concept names. Defaults to the 13 Med-MICN dermatology concepts.",
    )
    parser.add_argument("--all-concepts", action="store_true", help="Use all available SkinCon concept columns.")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--quick-debug-subset", dest="quick_debug_subset", action="store_true")
    subset.add_argument("--full-dataset", dest="quick_debug_subset", action="store_false")
    parser.set_defaults(quick_debug_subset=False)
    parser.add_argument("--samples-per-class", type=int, default=50)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--keep-do-not-consider", dest="drop_do_not_consider", action="store_false")
    parser.set_defaults(drop_do_not_consider=True)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--zero-fraction-threshold", type=float, default=0.5)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--svis-batch-size", type=int, default=32)
    parser.add_argument("--mobilenet-weights", choices=["imagenet", "none"], default="imagenet")
    parser.add_argument("--concept-epochs", type=int, default=30)
    parser.add_argument("--concept-learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-heatmaps", dest="generate_heatmaps", action="store_false")
    parser.set_defaults(generate_heatmaps=True)
    parser.add_argument("--max-heatmap-cases-per-group", type=int, default=5)
    parser.add_argument("--no-spatial-concept-salience", dest="spatial_concept_salience", action="store_false")
    parser.set_defaults(spatial_concept_salience=True)
    parser.add_argument("--skip-rulefit", dest="run_rulefit", action="store_false")
    parser.set_defaults(run_rulefit=True)
    parser.add_argument("--rulefit-python", type=Path, default=Path(".venv310-rulefit/bin/python"))
    parser.add_argument("--rulefit-n-estimators", type=int, default=100)
    parser.add_argument("--rulefit-tree-size", type=int, default=4)
    parser.add_argument("--rulefit-max-rules", type=int, default=100)
    parser.add_argument("--list-concepts", action="store_true", help="Print available DDI concepts and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_concepts:
        for concept in available_ddi_concepts(concept_csv=args.concept_csv, image_root=args.image_root):
            print(concept)
        return

    result = run_ddi_experiment(
        DDIExperimentConfig(
            image_root=args.image_root,
            metadata_csv=args.metadata_csv,
            concept_csv=args.concept_csv,
            outputs_dir=args.outputs_dir,
            run_name=args.run_name,
            concept_names=_parse_concepts(args.concepts),
            use_all_concepts=args.all_concepts,
            quick_debug_subset=args.quick_debug_subset,
            samples_per_class=args.samples_per_class,
            test_fraction=args.test_fraction,
            random_seed=args.random_seed,
            drop_do_not_consider=args.drop_do_not_consider,
            top_k=args.top_k,
            zero_fraction_threshold=args.zero_fraction_threshold,
            image_size=args.image_size,
            svis_batch_size=args.svis_batch_size,
            mobilenet_weights=None if args.mobilenet_weights == "none" else args.mobilenet_weights,
            concept_epochs=args.concept_epochs,
            concept_learning_rate=args.concept_learning_rate,
            generate_heatmaps=args.generate_heatmaps,
            max_heatmap_cases_per_group=args.max_heatmap_cases_per_group,
            spatial_concept_salience=args.spatial_concept_salience,
            run_rulefit=args.run_rulefit,
            rulefit_python=args.rulefit_python,
            rulefit_n_estimators=args.rulefit_n_estimators,
            rulefit_tree_size=args.rulefit_tree_size,
            rulefit_max_rules=args.rulefit_max_rules,
        )
    )
    arguments_path = Path(result["run_root"]) / "config" / "arguments.txt"
    arguments_path.write_text("python -m ss_virulex.run_ddi_experiment " + " ".join(sys.argv[1:]) + "\n", encoding="utf-8")
    print("\nDDI SS-VIRULEX outputs:")
    for key, value in result.items():
        if key == "summary":
            continue
        print(f"  {key}: {value}")


def _parse_concepts(raw: str) -> list[str]:
    if not raw.strip():
        return list(DEFAULT_DERMATOLOGY_CONCEPTS)
    return [item.strip() for item in raw.split(",") if item.strip()]


if __name__ == "__main__":
    main()
