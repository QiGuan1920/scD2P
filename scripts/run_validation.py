"""Run one selected scD2P downstream validation workflow.

Examples:
    python scripts/run_validation.py internal-loo --adata data/mix.h5ad \\
        --model model_export/mix/model_components.pkl --smiles data/drug_smiles.csv
    python scripts/run_validation.py pathway-overlap --adata data/data.h5ad \\
        --basal-enrichment results/basal.csv --pert-enrichment results/pert.csv

Each invocation runs only the selected subcommand. There is intentionally no
command that launches every validation workflow at once.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path


def _load_adata(path: str):
    import scanpy as sc

    return sc.read_h5ad(path)


def _load_pickle(path: str):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _run_internal_loo(args: argparse.Namespace) -> None:
    from scD2P import perturbation_prediction as workflow

    adata = _load_adata(args.adata)
    model = _load_pickle(args.model)
    workflow.export_dir = Path(args.output_dir)
    workflow.perturbation_prediction(
        adata,
        model,
        workflow.load_drug_features(args.smiles),
        args.dataset,
        maccs_desc_path=args.maccs_description,
        alpha=args.alpha,
        scheme=args.scheme,
        include_feature_attribution=args.feature_attribution,
    )


def _run_cross_dataset(args: argparse.Namespace) -> None:
    from scD2P import cross_dataset as workflow

    adata_train = _load_adata(args.train_adata)
    adata_test = _load_adata(args.test_adata)
    model_train = _load_pickle(args.train_model)
    model_test = _load_pickle(args.test_model)
    workflow.export_dir = str(Path(args.output_dir))
    features = workflow.load_drug_features(args.smiles)
    detail, summary = workflow.cross_dataset_prediction(
        adata_train,
        model_train,
        adata_test,
        model_test,
        features,
        args.train_name,
        args.test_name,
        alpha=args.alpha,
        top_k=args.top_k,
    )
    print(f"Saved cross-dataset results under: {args.output_dir}")
    print(f"Evaluated combinations: {len(detail)}; summary rows: {len(summary)}")


def _run_external(args: argparse.Namespace) -> None:
    from scD2P import external_prediction as workflow

    adata_ref = _load_adata(args.reference_adata)
    adata_new = _load_adata(args.new_adata)
    model_ref = _load_pickle(args.reference_model)
    features = workflow.load_drug_features(args.smiles)
    detail, summary, predictions = workflow.predict_perturbation_new_dataset(
        adata_new,
        model_ref,
        adata_ref,
        features,
        args.prefix,
        pert_col=args.perturbation_col,
        ctrl_label=args.control_label,
        cell_line_col=args.cell_line_col,
        alpha=args.alpha,
        top_k=args.top_k,
    )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "external_prediction_detail.csv", index=False)
    summary.to_csv(output / "external_prediction_summary.csv", index=False)
    print(f"Saved {len(predictions)} prediction groups to: {output}")


def _run_sensitivity(args: argparse.Namespace) -> None:
    from scD2P import sensitivity as workflow

    adata_train = _load_adata(args.train_adata)
    adata_new = _load_adata(args.new_adata)
    model_train = _load_pickle(args.train_model)
    workflow.export_dir = args.output_dir
    result = workflow.train_and_predict_sensitivity(
        adata_train,
        model_train,
        args.ic50,
        adata_new,
        args.drugs,
        prefix=args.prefix,
        label_col=args.label_col,
        cell_line_col=args.cell_line_col,
        ic50_col=args.ic50_col,
        alpha_cls=args.alpha,
        seed=args.seed,
    )
    if result is not None:
        print("Sensitivity validation completed.")
        print(f"Output directory: {Path(args.output_dir) / args.prefix}")


def _run_pathway_overlap(args: argparse.Namespace) -> None:
    from scD2P.pathway_overlap import pathway_overlap_reproducibility

    adata = _load_adata(args.adata)
    result = pathway_overlap_reproducibility(
        adata,
        sig_csv_basal=args.basal_enrichment,
        sig_csv_pert=args.pert_enrichment,
        export_dir=args.output_dir,
        pathway_col=args.pathway_col,
        active_mode=args.active_mode,
        top_k=args.top_k,
        z_thresh=args.z_threshold,
        min_cells=args.min_cells,
        cell_line_col=args.cell_line_col,
        perturbation_col=args.perturbation_col,
        replicate_col=args.replicate_col,
        is_ctrl_col=args.is_control_col,
    )
    print(f"Pathway overlap completed for replicates: {result['rep1']} and {result['rep2']}")
    print(f"Output directory: {args.output_dir}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run exactly one selected scD2P validation workflow."
    )
    subparsers = parser.add_subparsers(dest="workflow", required=True)

    internal = subparsers.add_parser("internal-loo", help="Run internal leave-one-drug-out Scheme A/B")
    internal.add_argument("--adata", required=True, help="Input AnnData .h5ad file")
    internal.add_argument("--model", required=True, help="Pickled model component dictionary")
    internal.add_argument("--smiles", required=True, help="CSV containing drug_name and SMILES")
    internal.add_argument("--maccs-description", default="MACCS.csv", help="MACCS key description CSV (used with --feature-attribution)")
    internal.add_argument("--dataset", required=True, help="Dataset label used in output files")
    internal.add_argument("--output-dir", default="model_export/internal_perturbation")
    internal.add_argument("--alpha", type=float, default=10.0)
    internal.add_argument("--scheme", choices=["A", "B", "both"], default="both")
    internal.add_argument("--feature-attribution", action="store_true", help="Also calculate MACCS feature attribution")
    internal.set_defaults(func=_run_internal_loo)

    cross = subparsers.add_parser("cross-dataset", help="Run one cross-dataset prediction direction")
    cross.add_argument("--train-adata", required=True)
    cross.add_argument("--train-model", required=True)
    cross.add_argument("--test-adata", required=True)
    cross.add_argument("--test-model", required=True)
    cross.add_argument("--smiles", required=True)
    cross.add_argument("--train-name", required=True)
    cross.add_argument("--test-name", required=True)
    cross.add_argument("--output-dir", default="model_export/cross_dataset")
    cross.add_argument("--alpha", type=float, default=10.0)
    cross.add_argument("--top-k", type=int, default=100)
    cross.set_defaults(func=_run_cross_dataset)

    external = subparsers.add_parser("external", help="Run prediction in one external dataset")
    external.add_argument("--reference-adata", required=True)
    external.add_argument("--reference-model", required=True)
    external.add_argument("--new-adata", required=True)
    external.add_argument("--smiles", required=True)
    external.add_argument("--prefix", required=True)
    external.add_argument("--output-dir", default="model_export/external_prediction")
    external.add_argument("--perturbation-col", default="perturbation")
    external.add_argument("--control-label", default="control")
    external.add_argument("--cell-line-col", default="cell_line")
    external.add_argument("--alpha", type=float, default=10.0)
    external.add_argument("--top-k", type=int, default=100)
    external.set_defaults(func=_run_external)

    sensitivity = subparsers.add_parser("sensitivity", help="Run drug sensitivity classification")
    sensitivity.add_argument("--train-adata", required=True)
    sensitivity.add_argument("--train-model", required=True)
    sensitivity.add_argument("--new-adata", required=True)
    sensitivity.add_argument("--ic50", required=True, help="IC50 metadata CSV")
    sensitivity.add_argument("--drugs", nargs="+", required=True)
    sensitivity.add_argument("--prefix", default="sensitivity_to_new")
    sensitivity.add_argument("--output-dir", default="model_export")
    sensitivity.add_argument("--label-col", default="sensitivity")
    sensitivity.add_argument("--cell-line-col", default="cell_line")
    sensitivity.add_argument("--ic50-col", default="IC50")
    sensitivity.add_argument("--alpha", type=float, default=1.0)
    sensitivity.add_argument("--seed", type=int, default=42)
    sensitivity.set_defaults(func=_run_sensitivity)

    pathway = subparsers.add_parser("pathway-overlap", help="Run replicate-level pathway reproducibility")
    pathway.add_argument("--adata", required=True)
    pathway.add_argument("--basal-enrichment", required=True)
    pathway.add_argument("--pert-enrichment", required=True)
    pathway.add_argument("--output-dir", default="model_export/pathway_overlap")
    pathway.add_argument("--pathway-col", default="geneset_short")
    pathway.add_argument("--active-mode", choices=["top_k", "threshold"], default="top_k")
    pathway.add_argument("--top-k", type=int, default=10)
    pathway.add_argument("--z-threshold", type=float, default=0.0)
    pathway.add_argument("--min-cells", type=int, default=5)
    pathway.add_argument("--cell-line-col", default="cell_line")
    pathway.add_argument("--perturbation-col", default="perturbation")
    pathway.add_argument("--replicate-col", default="replicate")
    pathway.add_argument("--is-control-col", default="is_ctrl")
    pathway.set_defaults(func=_run_pathway_overlap)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
