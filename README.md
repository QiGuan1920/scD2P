# scD2P

**scD2P** is an interpretable framework for modeling drug-induced perturbation programs from single-cell drug perturbation transcriptomic data.

The model separates drug-associated transcriptional changes from intrinsic basal cellular states by using a basal state-corrected residual decomposition strategy. It learns basal programs from control cells, estimates expected unperturbed expression, and decomposes drug-induced residual expression into low-dimensional perturbation programs.

## Key features

- Learn robust non-negative basal programs from control cells.
- Estimate basal full-gene expression using a regularized expression model.
- Extract signed perturbation programs from residual expression using Incremental PCA.
- Project external datasets into a fitted reference program space.
- Annotate basal and perturbation programs using pathway enrichment.
- Evaluate program reproducibility across experimental replicates.
- Support downstream tasks such as mechanism-of-action-labeled drug clustering, perturbation expression prediction, and drug sensitivity classification.

## Repository structure

```text
scD2P/
├── scD2P/
│   ├── __init__.py
│   ├── model.py                    # Core model fitting and reference projection
│   ├── utils.py                    # Matrix, batching, and input validation utilities
│   ├── enrichment.py               # Pathway enrichment and program annotation
│   ├── pathway_overlap.py          # Replicate-level pathway reproducibility
│   ├── benchmarking.py             # General downstream benchmarking helpers
│   ├── metrics.py                  # Regression, expression, and classification metrics
│   ├── sensitivity.py              # Drug sensitivity classification
│   ├── cross_dataset.py             # Cross-dataset perturbation prediction
│   ├── external_prediction.py       # Perturbation prediction in external datasets
│   └── perturbation_prediction.py   # Internal leave-one-drug-out evaluation
├── examples/
│   └── quick_start.py               # Minimal model-fitting example
├── scripts/
│   └── run_validation.py            # Selective command-line validation runner
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Installation

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/QiGuan1920/scD2P.git
cd scD2P
pip install -e .
```

The core model, enrichment, projection, and benchmarking utilities are installed with the base package. Install optional dependencies for plotting, development, or chemistry-based drug descriptors as needed:

```bash
pip install -e ".[plot]"
pip install -e ".[dev]"
pip install -e ".[chemistry]"
```

The `chemistry` extra installs RDKit, which is required by the drug-feature and SMILES-based prediction modules.

## Input data format

The core model expects an `AnnData` object containing:

- `adata.layers['lognorm']`: normalized expression matrix. Set `layer=None` in the model API to use `adata.X` instead.
- `adata.obs['perturbation']`: perturbation label for each cell.
- `adata.var_names`: gene symbols or gene identifiers.
- A control label matching `ctrl_label` (default: `"control"`) in the perturbation column.

The replicate-level pathway reproducibility analysis additionally expects:

- `adata.obs['cell_line']`: cell line identifier.
- `adata.obs['replicate']`: replicate identifier.
- `adata.obs['is_ctrl']`: Boolean control-cell indicator.
- `adata.obsm['X_zb']` and `adata.obsm['X_zp']`: basal and perturbation program scores.

Drug-level prediction modules additionally require drug SMILES mappings and the metadata columns documented by their function arguments (typically cell-line and perturbation labels). Sensitivity classification also requires an IC50 table with the requested drug, cell-line, and response columns.

## Python quick start

```python
import scanpy as sc
from scD2P import fit_scD2P, save_model

adata = sc.read_h5ad("data/example.h5ad")

model, outputs = fit_scD2P(
    adata,
    n_basal=16,
    n_pert=16,
    ctrl_label="control",
    perturbation_col="perturbation",
    layer="lognorm",
)

save_model(model, "outputs/scD2P_model.joblib")
adata.write_h5ad("outputs/example_with_scD2P_embeddings.h5ad")
```

After fitting, scD2P stores three cell-level representations in `adata.obsm`:

- `adata.obsm['X_zb']`: basal program scores.
- `adata.obsm['X_zp']`: perturbation program scores.
- `adata.obsm['X_z']`: concatenated basal and perturbation scores.

A fitted model can be applied to a new dataset with the same reference gene space:

```python
from scD2P import load_model, project_adata

model = load_model("outputs/scD2P_model.joblib")
adata_new = sc.read_h5ad("data/external.h5ad")
project_adata(adata_new, model, layer="lognorm")
```

## Pathway analysis

Use the enrichment utilities to annotate basal or perturbation programs with a GMT gene-set collection:

```python
from scD2P.enrichment import (
    load_gmt,
    annotate_programs_enrichment,
    export_enrichment_results,
)

gene_sets = load_gmt("data/h.all.v2026.1.Hs.symbols.gmt")
annotations, enrichment_df = annotate_programs_enrichment(
    model.h_basal,
    model.var_names,
    gene_sets,
    program_prefix="basal",
)
export_enrichment_results(
    enrichment_df,
    annotations,
    "outputs/enrichment",
    prefix="basal",
)
```

`pathway_overlap_reproducibility` compares replicate-level pathway sets for control and perturbed cells. It writes control, drug, and summary CSV files to the selected output directory.

## Downstream prediction modules

The notebook-derived analysis workflows are available as independent Python modules:

- `scD2P.sensitivity`: `train_and_predict_sensitivity` trains a drug-sensitivity classifier and evaluates predictions in a new dataset.
- `scD2P.cross_dataset`: `cross_dataset_prediction` evaluates perturbation-expression prediction across datasets.
- `scD2P.external_prediction`: `predict_perturbation_new_dataset` predicts perturbation responses in an external dataset.
- `scD2P.perturbation_prediction`: `perturbation_prediction` performs internal leave-one-drug-out (LOO) evaluation using Scheme A (within-cell-line) and Scheme B (pooled across cell lines).

The LOO workflow reports program-score and reconstructed-expression metrics, and evaluates the overlap of the top 100 differentially expressed genes (DE100). In expression reconstruction, the PCA reference mean is added back before evaluation. Drug-feature workflows use MACCS fingerprints and molecular descriptors derived from SMILES; install the `chemistry` extra before using them.

These analysis functions are exposed as Python APIs rather than hard-coded notebook execution cells. Supply input objects, model components, metadata columns, and output paths explicitly when calling them. The notebook-specific local dataset paths and execution variables are intentionally excluded from the package. The notebook-derived prediction modules consume component dictionaries exported by the notebook (for example, dictionaries containing `H_basal`, `ridge_coef`, `ipca_components`, and `ipca_mean`); they do not directly consume the `scD2PModel` dataclass returned by `fit_scD2P`.

## Selective validation from the command line

`scripts/run_validation.py` provides a command-line entry point for the downstream validation workflows. Each invocation runs **only the selected workflow**; it does not execute all validation analyses or print every result in one run.

List the available workflows and their arguments:

```bash
python scripts/run_validation.py --help
python scripts/run_validation.py internal-loo --help
python scripts/run_validation.py cross-dataset --help
python scripts/run_validation.py external --help
python scripts/run_validation.py sensitivity --help
python scripts/run_validation.py pathway-overlap --help
```

Run one validation at a time:

```bash
# Run only Scheme A; use --scheme B or --scheme both to select another option
python scripts/run_validation.py internal-loo \
  --adata data/mix.h5ad \
  --model model_export/mix/model_components.pkl \
  --smiles data/drug_smiles.csv \
  --dataset mix --scheme A

# One direction of cross-dataset perturbation prediction
python scripts/run_validation.py cross-dataset \
  --train-adata data/source.h5ad \
  --train-model model_export/source/model_components.pkl \
  --test-adata data/target.h5ad \
  --test-model model_export/target/model_components.pkl \
  --smiles data/source_drug_smiles.csv \
  --train-name source --test-name target

# Prediction in one external dataset
python scripts/run_validation.py external \
  --reference-adata data/reference.h5ad \
  --reference-model model_export/reference/model_components.pkl \
  --new-adata data/external.h5ad \
  --smiles data/external_drug_smiles.csv \
  --prefix reference_to_external

# Drug sensitivity classification
python scripts/run_validation.py sensitivity \
  --train-adata data/train.h5ad \
  --train-model model_export/train/model_components.pkl \
  --new-adata data/new.h5ad \
  --ic50 data/ic50.csv \
  --drugs DrugA DrugB

# Replicate-level pathway reproducibility
python scripts/run_validation.py pathway-overlap \
  --adata data/with_program_scores.h5ad \
  --basal-enrichment results/basal_enrichment_significant.csv \
  --pert-enrichment results/pert_enrichment_significant.csv
```

All file paths and column names are configurable through command-line arguments. Use the corresponding subcommand's `--help` output to see optional parameters. For internal LOO, choose `--scheme A`, `--scheme B`, or `--scheme both`; feature attribution is skipped unless `--feature-attribution` is supplied. The default output locations are under `model_export/`; use `--output-dir` to change them where supported. The cross-dataset command evaluates one direction per invocation, so run it again with source and target exchanged if the reverse direction is also required.

## Evaluation utilities

`scD2P.metrics` provides safe Pearson and Spearman correlations, regression metrics, expression metrics, and classification metrics. `scD2P.benchmarking` provides condition-level aggregation, clustering consistency, leave-one-group-out regression and classification, and expression reconstruction helpers.
