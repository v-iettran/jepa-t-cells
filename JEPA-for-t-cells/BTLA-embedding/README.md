# JEPA BTLA CSLS embedding pipeline

Two versions of the exp4 Arm A gene embedding run through the
[BTLA CSLS multi-omics track](https://github.com/.../BulkFormer/BTLA_CSLS_multiomics/README_NEW_EMBEDDING_MODEL.md)
(08b CSLS ranking + 08f CRISPRi confirmation).

## Versions

| Slug | Embedding source | Description |
|------|------------------|-------------|
| **jepa_context** | BTLA bulk RNA-seq → JEPA encoder | Contextual per-gene transformer output (`gene_z`), collapsed across 27 BTLA samples by **expression-weighted mean** |
| **jepa_query** | `gene_query()` from frozen encoder | Cell-agnostic ESM2 identity + trained projection heads; **no BTLA expression context** |
| **jepa_context_armB** | Same as jepa_context, **exp4 Arm B (SIGReg)** encoder | Best available checkpoint `step=160000.ckpt`; bulk OOD ratio ≈ 0.98 |
| **jepa_query_armB** | Same as jepa_query, **exp4 Arm B** encoder | From `runs/gene_embeddings/exp4_armB_best_gene_query.npz` |

Both Arm A tracks use encoder `runs/exp4_armA/ema_target_encoder.pt`. Arm B tracks use `runs/exp4_armB/encoder_step160k.pt` (extracted from `step=160000.ckpt`). All use the same 2000-gene HVG vocabulary (exp3/exp4) and `batch_mode=none`.

## Quick start

```bash
cd JEPA-for-t-cells
bash BTLA-embedding/run_pipeline.sh          # Arm A (default)
bash BTLA-embedding/run_pipeline_armB.sh   # Arm B (SIGReg, step=160k)
```

Or step by step:

```bash
export PYTHONPATH=src

# Export embedding bundles
python scripts/export_btla_jepa_embeddings.py --out-root BTLA-embedding

# CSLS TF ranking (08b)
python scripts/btla_csls_track.py --model-slug jepa_context
python scripts/btla_csls_track.py --model-slug jepa_query

# CRISPRi confirmation (08f)
python scripts/btla_crispri_track.py --model-slug jepa_context
python scripts/btla_crispri_track.py --model-slug jepa_query
```

## Output layout

```
BTLA-embedding/
  data/
    jepa_context/          embeddings.npy, gene_ids.txt, meta.json
    jepa_query/
    jepa_context_armB/     Arm B (SIGReg) contextual track
    jepa_query_armB/
  external_bulk/           raw JEPA bulk run (gene_z per sample)
  results/
    jepa_context/
      btla_vs_tcr_jepa_context_csls_tf_ranking.csv
      btla_tf_jepa_context_top25.csv
      nb08f_jepa_context_csls_top25_crispri_confirmation.csv
      jepa_context_csls_summary.json
    jepa_query/
      ... (same pattern)
    jepa_context_armB/
      ... (same pattern, slug suffix _armB)
    jepa_query_armB/
```

## CSLS parameters (fixed, same as BulkFormer/GREmLN)

- Seed contrast: `BTLA_TCR_vs_TCR` (4 h DEG panel from `08a`)
- CSLS k = 10, top-100 neighbours
- Ranking scope: human TF list ∩ embedding genes (~193 TFs for JEPA's 2000-gene vocab)

## Sanity check (after 08b)

```python
import pandas as pd
for m in ("jepa_context", "jepa_query"):
    rank = pd.read_csv(f"BTLA-embedding/results/{m}/btla_vs_tcr_{m}_csls_tf_ranking.csv")
    print(m, "TFs ranked:", len(rank))
    print(rank.nsmallest(5, f"{m}_csls_rank")[["gene", f"{m}_fold_enrichment"]])
```

## Not yet run (require manual steps / shared union)

- **08g Integrated figure** — depends on completing manual Paperclip grading for `pending_review` TFs, then adapt `08g_bulkformer_integrated_evidence.ipynb`

Copy/adapt the BulkFormer notebooks (`08g_bulkformer_*`) with search-replace `bulkformer` → `jepa_context` or `jepa_query` for the integrated figure.

## Paperclip & multi-omics (automated scripts)

With `PAPERCLIP_API_KEY` set, `run_pipeline.sh` also runs:

| Step | Script | Outputs |
|------|--------|---------|
| 08d search | `scripts/run_btla_paperclip.py` | `data/paperclip/nb08d_<slug>/raw/*.txt`, evidence cards |
| 08d grade | `scripts/grade_btla_paperclip.py` | inherits grades from BulkFormer/nb04/nb08d where TF overlaps |
| 08d panel | `scripts/btla_paperclip_panel.py` | `btla_tf_<slug>_top25_paperclip.csv` + `_matrix.png` |
| 08e multi-omics | `scripts/btla_multiomics_track.py` | `btla_tf_<slug>_top25_multiomics_matrix.csv/png` (+ `_focus`) |

Multi-omics data: `BulkFormer/BTLA_CSLS_multiomics/data/multiomics/` (DEG, proteomics, phospho, TF activity, BIONIC xlsx files).

## Caveats

1. **OOD compression:** `jepa_context` bulk embeddings show ~16× smaller cell-to-cell scale than in-distribution single-cell controls (ratio ≈ 0.06). Interpret `jepa_context` rankings with skepticism.
2. **Small vocabulary:** JEPA ranks only ~193 TFs (2000 HVG genes) vs BulkFormer's ~1,811. Fold-enrichment values are **not comparable** across models — compare ranks and overlap.
3. **jepa_query** is independent of BTLA expression; it reflects learned gene identity only.
