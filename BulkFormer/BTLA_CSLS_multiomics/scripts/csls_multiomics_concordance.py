#!/usr/bin/env python
"""Concordance of GREmLN CSLS BTLA output with multi-omics DE (proteome / phospho / mRNA / TF activity).

Anchor (saved earlier):
  results/gremln_csls_gene_scores_broad.csv   (1,599 genes, score=deg_neighbours_top100)
  results/gremln_csls_tf_recovery_broad.csv   (164 TFs, score + fold + hypergeom + FDR)
  results/gremln_centroid_updown_signed_broad.csv  (signed up/down centroid -> direction)

Omics (supervisor's Drive export, unpacked under data/multiomics/):
  Proteomics  WP_DEP_wide_statistics.xlsx     contrast 'Btla_*' = BTLA vs TCR  (verified empirically)
  Phospho     DEPPs_All_statistics.xlsx       per-contrast sheets; site->Gene
  mRNA        DEG_wide_statistics.xlsx         BTLAvsTCR_* / TCRvsUC_*
  TFactivity  TFactivitiesALL.xlsx            decoupleR ULM; has BTLA_vsUC_* (matches GREmLN) + BTLAvsTCR_*

Significance (Methods.docx):
  proteins & phosphosites : adj.P.Val < 0.05  &  |log2FC| > log2(1.3)=0.378
  transcripts             : padj      < 0.05  &  |log2FC| > log2(1.5)=0.585
  TF / kinase activities  : p_value   < 0.05

Tests per (modality, contrast, timepoint):
  - rank-based AUROC + Mann-Whitney: is CSLS score higher for DE vs non-DE features
    (over the intersection universe = GREmLN genes measured in that modality)?
  - top-25 overlap hypergeometric on the intersection universe.
TF activity additionally: Spearman(CSLS score, |activity|) and sign concordance with signed centroid.
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, mannwhitneyu, spearmanr

ROOT = "/mnt/R0/Projects/POIAZ/gmorgan/gremln-tcells"
MM = f"{ROOT}/data/multiomics"
LFC_PROT = np.log2(1.3)   # 0.378
LFC_RNA = np.log2(1.5)    # 0.585
TOPK = 25

PROT = f"{MM}/Proteomics/@Proteomics/Tables/WP_DEP_wide_statistics.xlsx"
PHOS = f"{MM}/Phosphoproteomics/@Phosphoproteomics/@Tables/DEPPs_All_statistics.xlsx"
MRNA = f"{MM}/Transcriptomics/@Transcriptomics/Tables/DEG_wide_statistics.xlsx"
TFAC = f"{MM}/Transcriptomics/@Transcriptomics/Tables/TFactivitiesALL.xlsx"


def auroc_mwu(score_de, score_non):
    """AUROC that DE features have higher CSLS score than non-DE, + MWU p."""
    n1, n2 = len(score_de), len(score_non)
    if n1 == 0 or n2 == 0:
        return np.nan, np.nan, n1, n2
    U, p = mannwhitneyu(score_de, score_non, alternative="greater")
    return U / (n1 * n2), p, n1, n2


def hyper_overlap(top_set, de_set, universe):
    """Hypergeometric P(overlap >= observed) for top_set vs de_set within universe."""
    uni = set(universe)
    top = set(top_set) & uni
    de = set(de_set) & uni
    M, n, N = len(uni), len(de), len(top)
    if N == 0 or n == 0:
        return np.nan, 0, N, n, M
    x = len(top & de)
    p = hypergeom.sf(x - 1, M, n, N)
    return p, x, N, n, M


def main():
    gene = pd.read_csv(f"{ROOT}/results/gremln_csls_gene_scores_broad.csv")
    tf = pd.read_csv(f"{ROOT}/results/gremln_csls_tf_recovery_broad.csv")
    gscore = dict(zip(gene.gene, gene.deg_neighbours_top100))
    G_universe = set(gene.gene)
    top25_genes = set(gene.sort_values("deg_neighbours_top100", ascending=False).gene.head(TOPK))
    top25_tfs = set(tf.sort_values("deg_neighbours_top100", ascending=False).gene.head(TOPK))

    rows = []

    def run_gene_level(modality, contrast_label, de_genes, measured_genes):
        uni = sorted(G_universe & set(measured_genes))
        de_in = set(de_genes) & set(uni)
        s_de = np.array([gscore[g] for g in uni if g in de_in])
        s_non = np.array([gscore[g] for g in uni if g not in de_in])
        auroc, mwu_p, n1, n2 = auroc_mwu(s_de, s_non)
        hp, x, N, n, M = hyper_overlap(top25_genes, de_in, uni)
        rows.append(dict(modality=modality, contrast=contrast_label, level="gene",
                         universe=len(uni), n_DE_in_universe=len(de_in),
                         auroc=auroc, mwu_p=mwu_p,
                         top25_overlap=x, top25_hyperg_p=hp))

    # ---- Proteomics (Btla = BTLA vs TCR) ----
    p = pd.read_excel(PROT)
    for t in ["20mn", "4h"]:
        sig = p[(p[f"Btla_{t}_adj.P.Val"] < 0.05) & (p[f"Btla_{t}_logFC"].abs() > LFC_PROT)]
        run_gene_level("proteomics", f"BTLAvsTCR_{t}",
                       set(sig.Gene.dropna()), set(p.Gene.dropna()))

    # ---- Phospho (per-contrast sheets; site -> Gene) ----
    xl = pd.ExcelFile(PHOS)
    for t in ["20mn", "4h"]:
        sh = f"Btla_{t}"
        d = xl.parse(sh)
        measured = set(d.Gene.dropna())
        sig = d[(d["adj.P.Val"] < 0.05) & (d["logFC"].abs() > LFC_PROT)]
        run_gene_level("phospho", f"BTLAvsTCR_{t}", set(sig.Gene.dropna()), measured)

    # ---- mRNA (BTLAvsTCR only in wide table) ----
    m = pd.read_excel(MRNA)
    for t in ["4h"]:
        fc, pa = f"BTLAvsTCR_{t}_log2FoldChange", f"BTLAvsTCR_{t}_padj"
        sig = m[(m[pa] < 0.05) & (m[fc].abs() > LFC_RNA)]
        run_gene_level("mRNA", f"BTLAvsTCR_{t}", set(sig.gene.dropna()), set(m.gene.dropna()))

    # ---- TF activities (TF level; BTLA_vsUC matches GREmLN, also BTLAvsTCR) ----
    a = pd.read_excel(TFAC)
    tfscore = dict(zip(tf.gene, tf.deg_neighbours_top100))
    tf_universe = set(tf.gene)
    sign = pd.read_csv(f"{ROOT}/results/gremln_centroid_updown_signed_broad.csv")
    signdir = dict(zip(sign.gene, np.sign(sign.centroid_cos_signed)))

    for contrast in ["BTLA_vsUC", "BTLAvsTCR"]:
        for t in ["1h", "4h"]:
            sc, pv = f"{contrast}_{t}_score", f"{contrast}_{t}_p_value"
            if sc not in a.columns:
                continue
            sub = a[["source", sc, pv]].dropna()
            measured = set(sub.source) & tf_universe
            de = set(sub[sub[pv] < 0.05].source) & tf_universe
            uni = sorted(measured)
            de_in = de & set(uni)
            s_de = np.array([tfscore[g] for g in uni if g in de_in])
            s_non = np.array([tfscore[g] for g in uni if g not in de_in])
            auroc, mwu_p, n1, n2 = auroc_mwu(s_de, s_non)
            hp, x, N, n, M = hyper_overlap(top25_tfs, de_in, uni)
            # rank concordance over shared TFs
            shared = sub[sub.source.isin(tf_universe)].copy()
            shared["csls"] = shared.source.map(tfscore)
            rho, rho_p = spearmanr(shared["csls"], shared[sc].abs())
            # sign concordance over shared significant TFs
            sig_shared = shared[shared[pv] < 0.05].copy()
            sig_shared["gremln_dir"] = sig_shared.source.map(signdir)
            sig_shared["omics_dir"] = np.sign(sig_shared[sc])
            both = sig_shared.dropna(subset=["gremln_dir"])
            concord = (both["gremln_dir"] == both["omics_dir"]).mean() if len(both) else np.nan
            rows.append(dict(modality="TF_activity", contrast=f"{contrast}_{t}", level="TF",
                             universe=len(uni), n_DE_in_universe=len(de_in),
                             auroc=auroc, mwu_p=mwu_p,
                             top25_overlap=x, top25_hyperg_p=hp,
                             spearman_abs=rho, spearman_p=rho_p,
                             sign_concord=concord, n_sign=len(both)))

    # ---- per-TF concordance detail (key biological artifact) ----
    det = tf[["gene", "deg_neighbours_top100", "fold_enrichment", "hypergeom_p", "fdr_bh"]].copy()
    det = det.rename(columns={"gene": "source", "deg_neighbours_top100": "csls_deg_nn",
                              "fold_enrichment": "csls_fold"})
    det["gremln_dir"] = det.source.map(signdir)
    am = a.set_index("source")
    for c in ["BTLA_vsUC", "BTLAvsTCR"]:
        for t in ["1h", "4h"]:
            sc = f"{c}_{t}_score"
            if sc in am.columns:
                det[f"{c}_{t}_score"] = det.source.map(am[sc])
                det[f"{c}_{t}_p"] = det.source.map(am[f"{c}_{t}_p_value"])
    det = det.sort_values("csls_deg_nn", ascending=False)
    det.to_csv(f"{ROOT}/results/csls_tf_activity_overlap.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(f"{ROOT}/results/csls_multiomics_concordance_summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.4g}")
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
