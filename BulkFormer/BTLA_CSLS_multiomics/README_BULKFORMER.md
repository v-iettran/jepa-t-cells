# BTLA CSLS multi-omics — BulkFormer embedding track

This adds **BulkFormer** as a third model track alongside the already-produced **GREmLN CSLS**
and **GENIE3** results, mirroring the descriptive `08a–08g` suite.

BulkFormer is a gene-embedding model, so it uses the **same CSLS seed-neighbour enrichment**
pipeline as the GREmLN path in `08b`: cosine similarity → CSLS (k=10) → hypergeometric
enrichment of `BTLA_TCR_vs_TCR` 4 h seeds among each gene's top-100 CSLS neighbours.
Only the embedding loader differs (BulkFormer per-gene vectors, Ensembl→HUGO mapped).
GENIE3 is a directed-GRN method and has no BulkFormer analogue, so it is not reproduced.

## Design decisions

- **Reuse, not recompute** for GREmLN/GENIE3: their input `runs/` (cd4_broad_750k h5ad,
  cd4_perturb_4khvg edges) are not available, so their **produced result CSVs** are used as the
  comparison tracks. BulkFormer is computed fresh from its embeddings and merged in.
- BulkFormer ranks **all 1,811 TFs** (full embedding vocabulary), versus GREmLN's 164 and
  GENIE3's 81 reachable TFs — its top-25 is drawn from a much larger pool, so absolute
  fold-enrichment values are not directly comparable across methods.

## BulkFormer notebooks (`notebooks/`)

| Notebook | Purpose | Key outputs |
| --- | --- | --- |
| **08b_bulkformer_track** | BulkFormer CSLS TF ranking; merges 3rd track into rank matrix | `btla_vs_tcr_bulkformer_csls_tf_ranking.csv`, `btla_tf_bulkformer_top25.csv`, augmented `btla_vs_tcr_tf_rank_matrix.csv` |
| **08c** (edited) | 3-way candidate union (GREmLN ∪ GENIE3 ∪ BulkFormer) | `btla_tf_top25_union.csv` (+`source`,`n_methods`,`in_BulkFormer_top25`), `btla_tf_candidate_union.csv` |
| **08d_bulkformer_paperclip** | Live Paperclip literature panel for BulkFormer top-25 | `btla_tf_bulkformer_top25_paperclip.csv` + matrix png |
| **08e_bulkformer_multiomics** | Multi-omics evidence matrix for BulkFormer top-25 (raw package) | `btla_tf_bulkformer_top25_multiomics_matrix(.png/_focus)` |
| **08f_bulkformer_crispri** | CD4 CRISPRi confirmation of BulkFormer CSLS seed targets | `nb08f_bulkformer_csls_top25_crispri_confirmation.csv`, chart, `nb08f_three_track_crispri_comparison.csv` |
| **08g_bulkformer_integrated_evidence** | Publication integrated figure | `fig_bulkformer_integrated_evidence.png/pdf` + table |

Original `08a`/`08b`/`08c` etc. remain for reference; `08b`'s GREmLN/GENIE3 cells are **not**
re-run (their inputs are absent).

## Inputs

Self-contained under this project root (symlinks in `data/`):

- BulkFormer gene embeddings: `data/bulkformer/BTLA_gene_embeddings.npy` (20,010×1,923) + `..._gene_ids.txt`
- Ensembl→symbol map: `data/bulkformer/bulkformer_gene_info.csv`
- 4 h DEG seeds: `data/btla_deg/{BTLAvsTCR,BTLA_vsUC,TCRvsUC}_4h_DEGs.csv`
- TF list: `resources/tf_lists/human_tfs_pySCENIC.txt` (1,839 TFs)
- CD4 CRISPRi: `data/raw/cd4_perturb/GWCD4i.DE_stats.h5ad`
- Raw multi-omics package: `data/multiomics/` (DEG/WP_DEP/DEPPs/TFactivities/R_GNN_Umap xlsx)
- Produced GREmLN/GENIE3 results + scripts: pulled into `results/btla_csls_multiomics/` and `scripts/`

## Paperclip & multi-omics provenance

- **08d Paperclip — live.** All 25 BulkFormer top-25 TFs were searched live against the Paperclip
  `abstracts` corpus (`scripts/run_nb08d_bulkformer_paperclip.py`, phenotype *TCR inhibition*,
  13 graded terms/TF, ~30 unique hits/TF) and graded by `scripts/grade_nb08d_bulkformer_cards.py`
  into `data/paperclip/nb08d_bulkformer/evidence_cards/`. The 7 TFs shared with the GREmLN/GENIE3
  top-25 carry judgements aligned with those tracks. Result: 3 strong (NR4A3, PRDM1, TBX21),
  13 moderate, 3 weak, 6 no-direct-evidence.
- **08e Multi-omics — raw package.** The original 08e was adapted with a flexible file resolver
  (`find_mm`) to the flat `data/multiomics/` layout and re-run over the 3-way candidate union, so
  all 25 BulkFormer TFs are scored across every available layer (mRNA, protein, phospho, TF
  activity, BIONIC). co-IP and kinase-activity tables are absent from this package and are skipped
  for **all** tracks (GREmLN/GENIE3/BulkFormer alike).

## Data caveats

- BulkFormer top-25 is drawn from a much larger TF pool (1,811) than GREmLN (164) or GENIE3 (81),
  so absolute fold-enrichment is not directly comparable across methods.
- GREmLN/GENIE3 raw `runs/` inputs remain unavailable; those tracks use their produced result CSVs.

## Re-run order

```bash
# 1) ranking + candidate union
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 08b_bulkformer_track.ipynb
jupyter nbconvert --to notebook --execute --inplace 08c_BTLA_TF_candidate_union.ipynb

# 2) raw multi-omics scoring (regenerates long evidence incl. BulkFormer candidates)
jupyter nbconvert --to notebook --execute --inplace 08e_BTLA_candidate_multiomics_evidence.ipynb
jupyter nbconvert --to notebook --execute --inplace 08e_bulkformer_multiomics.ipynb

# 3) live Paperclip (needs network + credential), then grade, then panel
cd ..
PAPERCLIP_API_KEY=... python scripts/run_nb08d_bulkformer_paperclip.py --source abstracts
python scripts/grade_nb08d_bulkformer_cards.py
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 08d_bulkformer_paperclip.ipynb

# 4) CRISPRi + integrated figure
jupyter nbconvert --to notebook --execute --inplace 08f_bulkformer_crispri.ipynb
jupyter nbconvert --to notebook --execute --inplace 08g_bulkformer_integrated_evidence.ipynb
```

(`08a` only needs re-running to regenerate the seed table; the produced seed table is already present.)

## Headline results

- BulkFormer CSLS top hits: ETS1, BATF, GFI1, FOSL1, IRF8, RORA, TBX21, NR4A3, PRDM1, RELB,
  RUNX3, BHLHE40 (4 seeds in top-25: HES6, HIC1, TBX21, NR4A3).
- Top-25 overlap: BulkFormer ∩ GENIE3 = 6 (BHLHE40, IRF8, NR4A3, PRDM1, TBX21, ZBTB32); BulkFormer ∩ GREmLN = 0.
- Integrated consensus tiers (rank + live literature + raw multi-omics + CRISPRi):
  - **Tier B (14):** BATF, BHLHE40, ETS1, FOSL1, GFI1, HIC1, IRF8, NR4A3, PRDM1, RELB, RUNX3, TBX21, VDR, ZBTB32
  - **Tier C (11):** ARID5B, GATA2, HES6, IRF7, NPDC1, NR1D1, RORA, SEMA4A, SETBP1, ZHX2, ZNF831
- Strongest combined support (strong literature + multi-omics): NR4A3, PRDM1, TBX21.
