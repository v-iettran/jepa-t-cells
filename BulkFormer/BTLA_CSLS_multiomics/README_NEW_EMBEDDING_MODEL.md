# Applying the BTLA CSLS multi-omics pipeline to a new embedding model

This guide explains how to run the **same descriptive review suite** (08a–08g style) for any
gene-embedding model, using the BulkFormer track as the template.

The only model-specific step is **loading your embeddings** and wiring them into the CSLS ranking
notebook (`08b_*_track`). Everything downstream (candidate union, Paperclip, multi-omics, CRISPRi,
integrated figure) reuses shared BTLA data and follows the same pattern.

---

## What the pipeline does (model-agnostic core)

For a fixed **BTLA vs TCR 4 h DEG seed panel** and a **human TF list**, the embedding track:

1. Builds a **cosine similarity** matrix over all genes in the embedding vocabulary
2. Applies **CSLS** local scaling (`k = 10`)
3. For each TF, counts how many **seed genes** appear in its **top-100 CSLS neighbours**
4. Ranks TFs by **hypergeometric fold enrichment** (and FDR)
5. Takes the **top-25** for downstream evidence layers:
   - Paperclip literature (phenotype: *TCR inhibition*)
   - Raw multi-omics package
   - CD4 CRISPRi confirmation of predicted seed targets
   - Integrated consensus figure

GREmLN and GENIE3 are **optional comparison tracks**. You can run your model **standalone** or as an
**additional track** merged into `btla_vs_tcr_tf_rank_matrix.csv`.

---

## Prerequisites

### Shared inputs (same for every model)

These already live under `BTLA_CSLS_multiomics/`:

| Input | Path | Notes |
|-------|------|-------|
| 4 h DEG seeds | `results/btla_csls_multiomics/btla_4h_deg_gene_level_table.csv` | From `08a`; contrast `BTLA_TCR_vs_TCR` |
| Human TF list | `resources/tf_lists/human_tfs_pySCENIC.txt` | 1,839 symbols, one per line |
| CD4 CRISPRi | `data/raw/cd4_perturb/GWCD4i.DE_stats.h5ad` | For 08f / 08g |
| Multi-omics package | `data/multiomics/*.xlsx` | For 08e |
| Paperclip SDK | `~/.paperclip/lib/gxl_paperclip` + `PAPERCLIP_API_KEY` | For 08d live search |

### Model-specific input: gene embeddings

You need a **per-gene embedding matrix** where rows align with gene identifiers that can be mapped
to **HUGO gene symbols** (same namespace as the DEG panel and TF list).

**Minimum files:**

```
data/<model_slug>/
  embeddings.npy          # float32, shape (N_genes, D)
  gene_ids.txt            # N lines, one ID per row (same order as .npy)
```

**Optional (if IDs are Ensembl, not symbols):**

```
data/<model_slug>/
  gene_info.csv           # columns: ensg_id (or id), gene_symbol
```

**Requirements:**

- Embeddings should be **per-gene** (not per-cell). Cell-level models must be collapsed to gene
  vectors first (e.g. mean expression-weighted pooling) using the same cells/condition as BTLA.
- Row order in `.npy` must match `gene_ids.txt` line-by-line.
- After symbol mapping, **deduplicate** to one row per HUGO symbol (first occurrence wins — same as
  BulkFormer loader).
- Genes not in the embedding are simply absent from ranking; TFs missing from the vocabulary will
  not appear in results.

### Embedding layout examples

**A — HUGO symbols directly in `gene_ids.txt`**

```python
# gene_ids.txt
TBX21
PRDM1
...
```

Loader: read IDs as symbols; no `gene_info.csv` needed.

**B — Ensembl IDs (BulkFormer layout)**

```python
# gene_ids.txt
ENSG00000088888
...
# gene_info.csv
ensg_id,gene_symbol
ENSG00000088888,TBX21
```

Use the existing `load_bulkformer_embeddings()` pattern in `08b_bulkformer_track.ipynb`.

**C — Arbitrary IDs with a mapping table**

Provide `gene_info.csv` with columns `id` → `gene_symbol` and adapt the loader accordingly.

---

## Choose your integration mode

### Mode 1 — Additional track (recommended for comparison)

Keep GREmLN/GENIE3 results and add your model as a fourth column family in the rank matrix.

- Copy/adapt BulkFormer notebooks and scripts (see below)
- Edit `08c_BTLA_TF_candidate_union.ipynb` to include your top-25
- Compare overlap: `top-25 ∩ GREmLN`, `top-25 ∩ GENIE3`, etc.

### Mode 2 — Standalone (new model only)

Skip GREmLN/GENIE3 merge steps:

- Run `08a` (seed table) if not already present
- Run your `08b_<model>_track.ipynb` but **omit** the rank-matrix merge cell (or write a fresh
  matrix with only your columns)
- Skip `08c` union logic that references GREmLN/GENIE3; build a simple top-25 CSV instead
- Run 08d / 08e / 08f / 08g variants for your model only

---

## Step-by-step setup

Pick a short **model slug** (lowercase, no spaces), e.g. `myembed`, `scgpt`, `genept`.

### 1. Place embedding files

```bash
MODEL=myembed
mkdir -p data/$MODEL
# copy or symlink:
#   data/$MODEL/embeddings.npy
#   data/$MODEL/gene_ids.txt
#   data/$MODEL/gene_info.csv   # if needed
```

### 2. Copy the BulkFormer notebook suite

```bash
cd notebooks
for nb in 08b_bulkformer_track \
          08d_bulkformer_paperclip \
          08e_bulkformer_multiomics \
          08f_bulkformer_crispri \
          08g_bulkformer_integrated_evidence; do
  cp ${nb}.ipynb ${nb/bulkformer/$MODEL}.ipynb
done

cd ../scripts
cp run_nb08d_bulkformer_paperclip.py  run_nb08d_${MODEL}_paperclip.py
cp grade_nb08d_bulkformer_cards.py    grade_nb08d_${MODEL}_cards.py
```

### 3. Search-and-replace inside copied files

Replace consistently (case-sensitive):

| Find | Replace with |
|------|----------------|
| `bulkformer` | `<model_slug>` |
| `BulkFormer` | `<ModelDisplayName>` |
| `BULKFORMER` | `<MODEL_SLUG_UPPER>` |
| `data/bulkformer/` | `data/<model_slug>/` |
| `nb08d_bulkformer` | `nb08d_<model_slug>` |

**Key paths to update in `08b_<model>_track.ipynb`:**

```python
EMB_NPY     = DATA / "<model_slug>" / "embeddings.npy"
GENE_IDS    = DATA / "<model_slug>" / "gene_ids.txt"
GENE_INFO   = DATA / "<model_slug>" / "gene_info.csv"   # or remove if symbols direct
```

**Output CSV column prefix** (throughout all notebooks):

```
<model_slug>_csls_score
<model_slug>_csls_rank
<model_slug>_fold_enrichment
<model_slug>_hypergeom_p
<model_slug>_fdr_bh
present_in_<model_slug>
```

**Output filenames:**

```
btla_vs_tcr_<model_slug>_csls_tf_ranking.csv
btla_tf_<model_slug>_top25.csv
btla_tf_<model_slug>_top25_paperclip.csv
btla_tf_<model_slug>_top25_multiomics_matrix.png
nb08f_<model_slug>_csls_top25_crispri_confirmation.csv
fig_<model_slug>_integrated_evidence.png
```

### 4. Implement / adapt the embedding loader

In `08b_<model>_track.ipynb`, the loader must return `(genes: list[str], X: np.ndarray)` where
`genes` are HUGO symbols and `X` is `float32` with one row per gene.

**BulkFormer reference** (`08b_bulkformer_track.ipynb`, cell 2):

```python
def load_embeddings(npy_path, ids_path, gene_info_path=None):
    X = np.load(npy_path).astype(np.float32)
    ids = [l.strip() for l in ids_path.read_text().splitlines() if l.strip()]
    assert len(ids) == X.shape[0]

    if gene_info_path and gene_info_path.exists():
        id_to_sym = (
            pd.read_csv(gene_info_path)
            .dropna(subset=["gene_symbol"])
            .drop_duplicates("ensg_id")
            .set_index("ensg_id")["gene_symbol"]
            .to_dict()
        )
        symbols = [id_to_sym.get(i, i) for i in ids]
    else:
        symbols = ids  # already HUGO

    seen, genes, rows = set(), [], []
    for i, sym in enumerate(symbols):
        if sym and sym not in seen:
            seen.add(sym)
            genes.append(sym)
            rows.append(i)
    return genes, X[rows]
```

**Do not change** unless you have a good reason:

| Parameter | Value | Role |
|-----------|-------|------|
| `CSLS_K` | 10 | Local neighbourhood size for CSLS |
| `TOPN_NEIGHBOURS` | 100 | Neighbours tested per gene for seed enrichment |
| Seed contrast | `BTLA_TCR_vs_TCR` | From `08a` deg table |
| Ranking scope | TF list ∩ embedding genes | Only TFs in both are scored |

### 5. Update `08c` candidate union (Mode 1 only)

In `08c_BTLA_TF_candidate_union.ipynb`, add your model alongside GREmLN/GENIE3:

- Read `rm_valid_<model> = rm.dropna(subset=["<model_slug>_csls_rank"])`
- Build `<model>_top25` / `<model>_top50` sets
- Add `in_<Model>_top25` columns and extend `source` / `n_methods` logic
- Include your top-25 genes in `btla_tf_candidate_union.csv` (needed for 08e long evidence)

If you skip this step, re-run `08e_BTLA_candidate_multiomics_evidence.ipynb` with a manually
extended candidate list, or your model-unique TFs will show `not_measured` in multi-omics.

### 6. Update `scripts/plot_integrated_evidence_figures.py` (08g)

If your model uses fold enrichment as the rank metric (like GREmLN/BulkFormer), ensure the
display formatter includes your model name:

```python
if model in ("GREmLN", "BulkFormer", "<ModelDisplayName>"):
    score_txt = f"FE={score:.2f}"
```

---

## Run order

From repo root `BTLA_CSLS_multiomics/`:

```bash
MODEL=<model_slug>
cd notebooks

# 0) Seeds (once)
jupyter nbconvert --to notebook --execute --inplace 08a_BTLA_4h_DEG_registry.ipynb

# 1) CSLS ranking + (optional) rank-matrix merge
jupyter nbconvert --to notebook --execute --inplace 08b_${MODEL}_track.ipynb
jupyter nbconvert --to notebook --execute --inplace 08c_BTLA_TF_candidate_union.ipynb   # Mode 1

# 2) Multi-omics (shared long evidence + model matrix)
jupyter nbconvert --to notebook --execute --inplace 08e_BTLA_candidate_multiomics_evidence.ipynb
jupyter nbconvert --to notebook --execute --inplace 08e_${MODEL}_multiomics.ipynb

# 3) Paperclip — search, grade, panel
cd ..
export PAPERCLIP_API_KEY=...
python scripts/run_nb08d_${MODEL}_paperclip.py --source abstracts
python scripts/grade_nb08d_${MODEL}_cards.py
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 08d_${MODEL}_paperclip.ipynb

# 4) CRISPRi + integrated figure
jupyter nbconvert --to notebook --execute --inplace 08f_${MODEL}_crispri.ipynb
jupyter nbconvert --to notebook --execute --inplace 08g_${MODEL}_integrated_evidence.ipynb
```

---

## Paperclip grading for a new model

Search is automated; **judgement is curated**.

1. `run_nb08d_<model>_paperclip.py` searches 13 graded terms per TF and writes raw logs +
   `searched_pending_grading` cards (top 10 papers per card).
2. You must **author grades** in `scripts/grade_nb08d_<model>_cards.py`:
   - Copy `grade_nb08d_bulkformer_cards.py` as a template
   - For each TF in your top-25, read `data/paperclip/nb08d_<model>/raw/{TF}.txt`
   - Assign `j` (strong/moderate/weak/no direct evidence found), `tier` (T1–T5), `direction`,
     `confidence`, and a one-line `rat`ionale grounded in returned hits
3. Re-run `08d_<model>_paperclip.ipynb` to refresh the CSV/PNG

**Grading rubric** (same as original pipeline):

| Judgement | When to use |
|-----------|-------------|
| **strong** | Gene-specific, T-cell-intrinsic, T1/T2 mechanistic link to TCR inhibition / exhaustion |
| **moderate** | Real T-cell biology but context-dependent or dual-direction |
| **weak** | T4 immune/cancer context only; correlative |
| **no direct evidence found** | T5; symbol collisions; unrelated biology despite many hits |

`paperclip_n_papers_found` = unique hits across all queries (raw log).  
`paperclip_n_papers_in_card` = papers actually reviewed for grading (max 10).

---

## Output checklist

After a successful run you should have:

```
results/btla_csls_multiomics/
  btla_vs_tcr_<model>_csls_tf_ranking.csv      # all ranked TFs
  btla_tf_<model>_top25.csv                    # shortlist
  btla_vs_tcr_tf_rank_matrix.csv               # merged matrix (Mode 1)
  btla_tf_<model>_top25_paperclip.csv + .png
  btla_tf_<model>_top25_multiomics_matrix.csv + .png (+ _focus)
  nb08f_<model>_csls_top25_crispri_confirmation.csv + .png
  fig_<model>_integrated_evidence.png / .pdf + _table.csv

data/paperclip/nb08d_<model>/
  raw/{TF}.txt
  evidence_cards/{TF}.json
```

---

## Sanity checks before trusting results

Run these after `08b`:

```python
import pandas as pd
rank = pd.read_csv("results/btla_csls_multiomics/btla_vs_tcr_<model>_csls_tf_ranking.csv")
print("TFs ranked:", len(rank))
print("Top 5:", rank.nsmallest(5, "<model>_csls_rank")[["gene", "<model>_fold_enrichment"]])
print("Seeds in top-25:", rank.nsmallest(25, "<model>_csls_rank").query("is_BTLA_vs_TCR_seed")["gene"].tolist())
```

**Expected:**

- Hundreds to ~2k TFs ranked (depends on embedding vocabulary ∩ TF list)
- Fold enrichment decreases monotonically with rank
- Some seed TFs may appear in top-25 (flagged; they are response genes, not independent discoveries)

**Common issues:**

| Symptom | Likely cause |
|---------|----------------|
| 0 TFs ranked | Symbol mismatch (IDs not mapped to HUGO); TF list uses different naming |
| Very few TFs ranked | Embedding covers only a small gene subset |
| All FE ≈ 1 | Seed panel empty or contrast filter wrong |
| CRISPRi all `no_arm` | TF not in GWCD4i screen; check `n_cells_target` column |
| Multi-omics all `—` | TF not in `btla_tf_candidate_union.csv`; re-run 08c or 08e |

---

## Important caveats

1. **Fold enrichment is not comparable across models** if they rank different TF pools (BulkFormer:
   ~1,811 TFs; GREmLN: 164; GENIE3: 81). Compare **ranks and overlap**, not raw FE.
2. **CSLS parameters are fixed** across embedding models for fair within-study comparison. Do not
   tune k or top-N per model unless you document a sensitivity analysis.
3. **Paperclip grades are manual** — a new model needs a new `G_<model>` grade table, not copy-paste
   from BulkFormer (except for TFs where you intentionally want aligned judgements).
4. **Integrated tiers (A/B/C)** require passing thresholds on rank + literature + omics + CRISPRi;
   a model with weak CRISPRi arms will skew toward Tier C regardless of CSLS rank.

---

## Minimal worked example (pseudocode)

```bash
# 1. Export your model
python export_my_model_embeddings.py \
  --out-npy data/myembed/embeddings.npy \
  --out-ids data/myembed/gene_ids.txt

# 2. Fork BulkFormer track
cp notebooks/08b_bulkformer_track.ipynb notebooks/08b_myembed_track.ipynb
# edit paths + column prefixes (bulkformer → myembed)

# 3. Run pipeline
jupyter nbconvert --execute --inplace notebooks/08b_myembed_track.ipynb
# ... continue with 08c–08g copies as above
```

---

## Files that are safe to leave unchanged

| File | Why |
|------|-----|
| `08a_BTLA_4h_DEG_registry.ipynb` | Defines seeds; model-independent |
| `08e_BTLA_candidate_multiomics_evidence.ipynb` | Scores all candidates in union |
| `scripts/run_nb04_paperclip.py` | Core search/parser; imported by model runners |
| `scripts/grade_nb04_cards.py` | Tier constants + card markdown helper |
| `data/multiomics/*` | Shared experimental package |
| `data/raw/cd4_perturb/*` | Shared CRISPRi screen |

---

## Reference: BulkFormer as the template

The working BulkFormer implementation in this repo is the canonical example:

- Ranking: `notebooks/08b_bulkformer_track.ipynb`
- Union: `notebooks/08c_BTLA_TF_candidate_union.ipynb` (BulkFormer columns)
- Full re-run order: `README_BULKFORMER.md`

When in doubt, diff your copied notebook against the BulkFormer original.
