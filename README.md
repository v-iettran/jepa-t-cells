# Code accompanying the GeneJEPA transcriptomics paper

This repository is a code-only reproducibility snapshot for the paper
**“Protein-Informed Gene Tokenization and Reconstruction Supervision Improve
JEPA Representations of T-cell Transcriptomics.”** It was assembled on
2026-07-25 from the working JEPA, BulkFormer, BTLA-analysis, and paper-figure
directories.

Datasets, trained checkpoints, cached embeddings, result tables, generated
figures, and API credentials are intentionally excluded. Those artifacts are
large, private, licensed separately, or unsafe to publish.
Stored outputs and execution counts were removed from the BulkFormer notebook.

## Directory layout

```text
repository-root/
├── JEPA-for-t-cells/
│   ├── configs/                 # Model 0 and Models 1/2 configurations
│   ├── src/jepa_poc/            # Data, model, training, baseline, and evaluation code
│   ├── scripts/                 # Training, four-task benchmark, diagnostics, BTLA analysis
│   └── BTLA-embedding/          # Arm A/B BTLA pipeline launchers and notes
├── BulkFormer/
│   ├── bulkformer_pipeline.ipynb
│   ├── model/                   # BulkFormer-147M configuration
│   ├── utils/                   # BulkFormer model implementation
│   └── BTLA_CSLS_multiomics/
│       └── scripts/             # CSLS, CRISPRi, Paperclip, and multi-omics workflows
└── figures/
    ├── make_benchmark_figures.py
    └── make_btla_figures.py
```

The original top-level names are preserved because several analysis scripts
resolve shared files relative to `JEPA-for-t-cells/` and `BulkFormer/`.

## Paper-to-code map

### Models and training

- **Model 0 (random gene identity, VICReg/EMA):**
  `configs/poc.yaml`, `scripts/train_jepa.py`,
  `src/jepa_poc/models/{encoder,jepa,predictor}.py`, and
  `src/jepa_poc/train/lit_module.py`.
- **Model 1 (ESM2 + reconstruction, VICReg/EMA; exp4 Arm A):**
  `configs/exp3.yaml`, `scripts/train_exp3.py --arm arm1 --within-batch`,
  `src/jepa_poc/models/{gene_tokenizer,jepa_recon}.py`, and
  `src/jepa_poc/train/lit_module_exp3.py`.
- **Model 2 (ESM2 + reconstruction, SIGReg; exp4 Arm B):**
  the same files as Model 1, using
  `scripts/train_exp3.py --arm arm2 --within-batch`.
- Shared preprocessing and masking:
  `scripts/prep_data.py` and `src/jepa_poc/data/`. The ESM2 protein-embedding
  construction helper is `src/jepa_poc/data/esm_embeddings.py`.

The names `arm1` and `arm2` in the training CLI correspond to the paper's
exp4 Arm A and exp4 Arm B recipes when `--within-batch` is enabled.

### Four evaluation tasks

- Build frozen embedding caches:
  `scripts/build_embeddings.py`.
- Task 1, held-out perturbation decode:
  `src/jepa_poc/eval/{tasks,perturbation,metrics,decoders}.py`.
- Task 2, perturbation retrieval:
  `src/jepa_poc/eval/{retrieval,string_ppi,tasks}.py`.
- Task 3, effect-size stratification:
  `src/jepa_poc/eval/tasks.py`.
- Task 4, cross-dataset transfer/agreement:
  `scripts/task5_exp4_armA.py` (the historical filename predates the paper's
  task renumbering).
- PCA-50 and scVI-10:
  `src/jepa_poc/eval/embedders.py` and `src/jepa_poc/eval/pools.py`.
- Benchmark orchestration:
  `scripts/score_benchmark.py`.
- Batch-token and collapse diagnostics:
  `scripts/exp4_armA_collapse_diagnostic.py`,
  `scripts/exp4_representation_checks.py`, and
  `scripts/{exp4_armA_gene_meanpool_eval,exp4_armA_pc_axis_diagnostic}.py`.

The source code retains its original five-task numbering. The manuscript
removes the linear-versus-nonlinear-gap task, so code Tasks 1/2, 3, 4, and 5
map to manuscript Tasks 1, 2, 3, and 4, respectively.

### Exploratory BTLA analysis

- JEPA context embeddings from the 27 bulk samples:
  `scripts/embed_external_bulk.py` and
  `scripts/export_btla_jepa_embeddings.py`.
- CSLS matrix and DEG-neighbourhood TF enrichment:
  `scripts/btla_csls_track.py`.
- CRISPRi target confirmation:
  `scripts/btla_crispri_track.py`.
- Paperclip search, grading, and evidence panel:
  `scripts/run_btla_paperclip.py`,
  `scripts/grade_btla_paperclip.py`, and
  `scripts/btla_paperclip_panel.py`.
- Multi-omics evidence matrix:
  `scripts/btla_multiomics_track.py`.
- Arm A and Arm B orchestration:
  `BTLA-embedding/run_pipeline.sh` and
  `BTLA-embedding/run_pipeline_armB.sh`.
- BulkFormer forward pass and 643-dimensional gene-token block:
  `BulkFormer/format_btla_for_bulkformer.py`,
  `BulkFormer/bulkformer_pipeline.ipynb`, `BulkFormer/model/`, and
  `BulkFormer/utils/`.
- Original BulkFormer-side CSLS/Paperclip/multi-omics logic:
  `BulkFormer/BTLA_CSLS_multiomics/scripts/`.

The paper reports **JEPA context embeddings only**. Some retained launchers also
contain the older `gene_query` branch because Arm B checkpoint extraction and
the original reproducibility workflow share its helper code; query-track
results are not used in the manuscript.

## Environment

Use Python 3.10 or newer. The core JEPA environment is:

```bash
cd JEPA-for-t-cells
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Additional BTLA/BulkFormer dependencies are listed in the top-level
`requirements-analysis.txt`. GPU-specific PyTorch and PyTorch Geometric wheels
may need to be installed using the instructions for the target CUDA version.

## Required external artifacts

Reproduction requires the following files, which are not included here:

1. The 12 CZI Primary Human CD4+ T Cell Perturb-seq `.h5ad` shards and the
   associated pseudobulk, DE-statistics, guide, and sample-metadata files.
   Expected relative paths are documented in `configs/poc.yaml` and
   `configs/exp3.yaml`.
2. A gene-to-canonical-protein sequence table from which
   `src/jepa_poc/data/esm_embeddings.py` can build ESM2 `esm2_t33_650M`
   embeddings, or the resulting file aligned to the 2,000-gene vocabulary
   (`data/processed/esm2_gene_embeddings.npz`).
3. The in-house 27-sample BTLA normalized bulk-expression matrix and
   multi-omics input tables.
4. The BulkFormer-147M checkpoint, graph, pretrained gene embedding, mask, and
   gene metadata expected by `bulkformer_pipeline.ipynb`.
5. STRING/CORUM/Reactome resources used by perturbation retrieval.
6. Trained Model 0, Arm A, and Arm B checkpoints, unless retraining from the
   supplied configurations.
7. A separately installed Paperclip client and a `PAPERCLIP_API_KEY` for new
   literature searches. Never commit this key.

The configurations record the expected file layout but contain no private
data or credentials.

## Known reproducibility gaps

- The current `build_embeddings.py` CLI builds JEPA caches. PCA-50 and scVI-10
  fitting remain implemented in `eval/embedders.py`, but the original driver
  branch that wrote their benchmark caches is no longer present.
- The original cross-dataset driver for Model 0, PCA-50, and scVI-10 is no
  longer present. `task5_exp4_armA.py` reproduces the Model 1/2 calculations
  but consumes a legacy Arce reference NPZ and merges legacy baseline results.
- Several BulkFormer downstream steps were notebook-only. The retained
  BulkFormer notebook and notebook-builder scripts preserve that logic, while
  the model-agnostic JEPA CSLS and CRISPRi scripts can be reused after arranging
  BulkFormer embeddings in their expected bundle layout.
- Live Paperclip search requires network access, its separately installed
  client, and `PAPERCLIP_API_KEY`.
- `figures/make_btla_figures.py` reads Paperclip and multi-omics tables, but its
  three CRISPRi summary fractions are fixed to the values reported in the
  manuscript rather than recalculated inside the plotting script.

## Minimal workflow

Run commands from `JEPA-for-t-cells/`.

```bash
export PYTHONPATH=src

# Prepare the common 2,000-HVG data split.
python scripts/prep_data.py --config configs/poc.yaml

# Build the aligned ESM2 archive used by Models 1 and 2.
python scripts/build_esm2_gene_embeddings.py \
  --sequence-table /path/to/canonical_protein_sequences.csv

# Model 0.
python scripts/train_jepa.py --config configs/poc.yaml

# Model 1 / exp4 Arm A.
python scripts/train_exp3.py \
  --config configs/exp3.yaml --arm arm1 \
  --within-batch --balanced-sampler --grad-checkpointing

# Model 2 / exp4 Arm B.
python scripts/train_exp3.py \
  --config configs/exp3.yaml --arm arm2 \
  --within-batch --balanced-sampler --grad-checkpointing
```

Build one cache per model with `scripts/build_embeddings.py`, then pass all
cache paths to `scripts/score_benchmark.py`. Use
`scripts/task5_exp4_armA.py` for the external transfer calculation; its
`--model-key`, `--encoder`, and input-cache arguments also support Arm B.
Rebuilding the missing baseline caches or legacy transfer reference requires
restoring the absent drivers described above.

For the BTLA tracks, set the external data/checkpoint paths required by the
launchers and run:

```bash
bash BTLA-embedding/run_pipeline.sh
bash BTLA-embedding/run_pipeline_armB.sh
```

Paperclip steps are skipped unless `PAPERCLIP_API_KEY` is set.

## Figures

`figures/make_benchmark_figures.py` reads recorded benchmark JSON/Markdown
artifacts. `figures/make_btla_figures.py` reads the three models' top-25,
Paperclip, multi-omics, and CRISPRi result tables. Those result artifacts are
not included because this folder is code-only; regenerate them first or place
them at the paths declared near the top of each script.

## Publication and repository hygiene

- Keep raw or processed expression data, model weights, generated results, and
  API credentials out of Git.
- Review dataset and checkpoint licenses before publishing download links.
- The source files are a snapshot of research code, not a polished software
  release; several workflows assume the directory layout above and substantial
  compute.
- Before public release, add the appropriate project license and archival
  metadata (for example, a DOI or commit hash) once those are decided.
