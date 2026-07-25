#!/usr/bin/env python
"""08e-style multi-omics evidence matrix for a JEPA BTLA CSLS top-25 track."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

JEPA_ROOT = Path(__file__).resolve().parent.parent
CSLS_ROOT = JEPA_ROOT.parent / "BulkFormer" / "BTLA_CSLS_multiomics"
MM = CSLS_ROOT / "data" / "multiomics"
PADJ_MAX = 0.05
RNA_LFC_MIN = np.log2(1.5)
PROT_LFC_MIN = np.log2(1.3)
STRONG_LEVELS = {"strong", "moderate"}

EVIDENCE_LAYERS = [
    ("mRNA", "transcriptomics", None),
    ("Protein", "proteomics", None),
    ("Phospho", "phosphoproteomics", None),
    ("co-IP", "coIP", None),
    ("TF activity", "tf_activity", None),
    ("Kinase", "kinase_activity", None),
    ("BIONIC", "bionic_gnn", None),
]
EVIDENCE_LAYERS_FOCUS = [
    ("mRNA", "transcriptomics", None),
    ("Protein", "proteomics", None),
    ("Phospho", "phosphoproteomics", None),
    ("co-IP", "coIP", None),
    ("TF act BTLA", "tf_activity", "BTLA_TCR_vs_TCR"),
    ("TF act TCR", "tf_activity", "TCR_vs_UC"),
    ("Kinase", "kinase_activity", None),
    ("BIONIC", "bionic_gnn", None),
]
SUPPORT_COLORS = {
    "strong": "#2d6a4f", "moderate": "#95d5b2", "not_significant": "#e9ecef",
    "hypothesis_only": "#ffd166", "not_measured": "#f8f9fa", "none": "#ffffff",
}


def find_mm(*names: str) -> Path:
    for name in names:
        p = MM / name
        if p.exists():
            return p
        matches = sorted(MM.glob(f"**/{name}"))
        if matches:
            return matches[0]
    return MM / names[0]


def support_from_p(adj_p, effect, lfc_min=RNA_LFC_MIN) -> str:
    if pd.isna(adj_p) or pd.isna(effect):
        return "not_measured"
    if adj_p >= PADJ_MAX or abs(effect) < lfc_min:
        return "not_significant"
    if adj_p < 0.01 and abs(effect) >= lfc_min * 1.5:
        return "strong"
    if adj_p < PADJ_MAX:
        return "moderate"
    return "weak"


def score_genes_from_raw(genes: list[str]) -> pd.DataFrame:
    rows = []
    gene_set = set(genes)

    def add_row(**kwargs):
        rows.append(kwargs)

    mrna_path = find_mm("DEG_wide_statistics.xlsx")
    if mrna_path.exists():
        mrna = pd.read_excel(mrna_path, sheet_name=0)
        for prefix, contrast in [("BTLAvsTCR", "BTLA_TCR_vs_TCR"), ("TCRvsUC", "TCR_vs_UC")]:
            for tp in ["1h", "4h", "24h"]:
                fc, pa = f"{prefix}_{tp}_log2FoldChange", f"{prefix}_{tp}_padj"
                if fc not in mrna.columns:
                    continue
                for _, r in mrna.iterrows():
                    gene = str(r["gene"])
                    if gene not in gene_set:
                        continue
                    eff, ap = r[fc], r[pa]
                    add_row(
                        gene=gene, evidence_layer="transcriptomics", contrast=contrast,
                        timepoint=tp, support_level=support_from_p(ap, eff),
                        adjusted_p=ap, direction="up" if eff > 0 else "down" if pd.notna(eff) else "",
                        bionic_cluster="",
                    )

    prot_path = find_mm("WP_DEP_wide_statistics.xlsx")
    if prot_path.exists():
        prot = pd.read_excel(prot_path, sheet_name=0)
        gene_col = "Gene" if "Gene" in prot.columns else "gene"
        for tp in ["2mn", "20mn", "4h", "24h"]:
            fc, pa = f"Btla_{tp}_logFC", f"Btla_{tp}_adj.P.Val"
            if fc not in prot.columns:
                continue
            for _, r in prot.iterrows():
                gene = str(r.get(gene_col, ""))
                if gene not in gene_set or gene == "nan":
                    continue
                eff, ap = r[fc], r[pa]
                add_row(
                    gene=gene, evidence_layer="proteomics", contrast="BTLA_TCR_vs_TCR",
                    timepoint=tp, support_level=support_from_p(ap, eff, lfc_min=PROT_LFC_MIN),
                    adjusted_p=ap, direction="up" if eff > 0 else "down" if pd.notna(eff) else "",
                    bionic_cluster="",
                )

    phos_path = find_mm("DEPPs_All_statistics.xlsx")
    if phos_path.exists():
        xls = pd.ExcelFile(phos_path)
        for sheet in xls.sheet_names:
            if not sheet.startswith("Btla_"):
                continue
            tp = sheet.replace("Btla_", "")
            df = pd.read_excel(phos_path, sheet_name=sheet)
            for _, r in df.iterrows():
                gene = str(r.get("Gene", ""))
                if gene not in gene_set or gene == "nan":
                    continue
                eff, ap = r.get("logFC"), r.get("adj.P.Val")
                add_row(
                    gene=gene, evidence_layer="phosphoproteomics", contrast="BTLA_TCR_vs_TCR",
                    timepoint=tp, support_level=support_from_p(ap, eff, lfc_min=PROT_LFC_MIN),
                    adjusted_p=ap, direction="up" if eff > 0 else "down" if pd.notna(eff) else "",
                    bionic_cluster="",
                )

    tfact_path = find_mm("TFactivitiesALL.xlsx")
    if tfact_path.exists():
        tfa = pd.read_excel(tfact_path, sheet_name=0)
        for prefix, contrast in [("BTLAvsTCR", "BTLA_TCR_vs_TCR"), ("TCRvsUC", "TCR_vs_UC"), ("BTLA_vsUC", "BTLA_TCR_vs_UC")]:
            for tp in ["1h", "4h", "24h"]:
                sc, pv = f"{prefix}_{tp}_score", f"{prefix}_{tp}_p_value"
                if sc not in tfa.columns:
                    continue
                for _, r in tfa.iterrows():
                    gene = str(r["source"])
                    if gene not in gene_set:
                        continue
                    score, pval = r[sc], r[pv]
                    sl = "moderate" if pd.notna(pval) and pval < PADJ_MAX else "not_significant"
                    add_row(
                        gene=gene, evidence_layer="tf_activity", contrast=contrast,
                        timepoint=tp, support_level=sl, adjusted_p=pval,
                        direction="up" if score > 0 else "down" if pd.notna(score) else "",
                        bionic_cluster="",
                    )

    bionic_path = find_mm("R_GNN_Umap.xlsx")
    if bionic_path.exists():
        bdf = pd.read_excel(bionic_path, sheet_name=0)
        gene_col = "gene" if "gene" in bdf.columns else "Gene"
        cl_col = "cluster" if "cluster" in bdf.columns else "Cluster"
        for _, r in bdf.iterrows():
            gene = str(r.get(gene_col, ""))
            if gene not in gene_set or gene == "nan":
                continue
            cl = str(r.get(cl_col, ""))
            add_row(
                gene=gene, evidence_layer="bionic_gnn", contrast="BIONIC",
                timepoint="", support_level="moderate" if cl else "not_measured",
                adjusted_p=np.nan, direction="", bionic_cluster=cl,
            )

    return pd.DataFrame(rows)


def compact_layer_evidence(long_evidence: pd.DataFrame, gene: str, layer_key: str, contrast=None):
    sub = long_evidence[(long_evidence["gene"] == gene) & (long_evidence["evidence_layer"] == layer_key)]
    if contrast is not None:
        sub = sub[sub["contrast"] == contrast]
    if sub.empty:
        return "—", "none"
    hits = sub[sub["support_level"].isin(STRONG_LEVELS)].copy()
    if not hits.empty:
        hits = hits.assign(_ord=hits["support_level"].map({"strong": 0, "moderate": 1})).sort_values(
            ["_ord", "adjusted_p"], na_position="last")
        r = hits.iloc[0]
        tp = str(r.get("timepoint", "") or "")
        d = r.get("direction", "")
        arrow = "↓" if d == "down" else "↑" if d == "up" else ("+" if d == "enriched" else "−" if d == "depleted" else "")
        prefix = "++" if r["support_level"] == "strong" else "·"
        if layer_key == "bionic_gnn":
            cl = str(r.get("bionic_cluster", "") or "")
            return f"{prefix}{cl[:10]}", r["support_level"]
        label = f"{prefix}{tp}{arrow}".strip() or prefix
        return label[:18], r["support_level"]
    if (sub["support_level"] == "not_significant").any():
        return "ns", "not_significant"
    if (sub["support_level"] == "hypothesis_only").any():
        return "hyp", "hypothesis_only"
    if (sub["support_level"] == "not_measured").any():
        return "—", "not_measured"
    return "—", "none"


def build_matrix(rank_df, rank_col, score_col, layers, long_evidence):
    rows, tier_grid = [], []
    for _, r in rank_df.iterrows():
        gene = r["gene"]
        row = {"TF": gene, "rank": int(r[rank_col]), "score": round(float(r[score_col]), 4)}
        tiers = []
        for label, layer_key, contrast in layers:
            txt, tier = compact_layer_evidence(long_evidence, gene, layer_key, contrast)
            row[label] = txt
            tiers.append(tier)
        rows.append(row)
        tier_grid.append(tiers)
    return pd.DataFrame(rows), tier_grid


def plot_matrix(matrix_df, tier_grid, layers, title, png_path):
    n, m = len(matrix_df), len(layers)
    fig, ax = plt.subplots(figsize=(max(10, m * 1.1), max(6, n * 0.35)))
    for i in range(n):
        for j in range(m):
            tier = tier_grid[i][j]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=SUPPORT_COLORS.get(tier, "#fff"), edgecolor="#ccc", lw=0.5))
            ax.text(j + 0.5, i + 0.5, str(matrix_df.iloc[i, j + 3]), ha="center", va="center", fontsize=6)
    ax.set_xlim(0, m)
    ax.set_ylim(0, n)
    ax.set_xticks(np.arange(m) + 0.5)
    ax.set_xticklabels([x[0] for x in layers], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels(matrix_df["TF"].tolist(), fontsize=8)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    handles = [mpatches.Patch(color=SUPPORT_COLORS[k], label=k) for k in SUPPORT_COLORS]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7)
    fig.tight_layout()
    fig.savefig(png_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def run_track(model_slug: str, out_root: Path) -> None:
    results_dir = out_root / "results" / model_slug
    rank_col = f"{model_slug}_csls_rank"
    score_col = f"{model_slug}_fold_enrichment"
    top25 = pd.read_csv(results_dir / f"btla_tf_{model_slug}_top25.csv")
    genes = top25["gene"].astype(str).tolist()

    base_long = pd.read_csv(CSLS_ROOT / "results/btla_csls_multiomics/btla_candidate_multiomics_long_evidence.csv")
    missing = sorted(set(genes) - set(base_long["gene"]))
    if missing:
        extra = score_genes_from_raw(missing)
        long_evidence = pd.concat([base_long, extra], ignore_index=True)
        print(f"[{model_slug}] scored {len(missing)} genes from raw multi-omics package")
    else:
        long_evidence = base_long

    covered = set(genes) & set(long_evidence["gene"])
    print(f"[{model_slug}] top-25 covered: {len(covered)}/25; missing: {sorted(set(genes) - covered)}")

    mat, tiers = build_matrix(top25, rank_col, score_col, EVIDENCE_LAYERS, long_evidence)
    mat_path = results_dir / f"btla_tf_{model_slug}_top25_multiomics_matrix.csv"
    mat.to_csv(mat_path, index=False)
    plot_matrix(mat, tiers, EVIDENCE_LAYERS, f"{model_slug} top-25 multi-omics", results_dir / f"btla_tf_{model_slug}_top25_multiomics_matrix.png")

    mat_f, tiers_f = build_matrix(top25, rank_col, score_col, EVIDENCE_LAYERS_FOCUS, long_evidence)
    mat_f_path = results_dir / f"btla_tf_{model_slug}_top25_multiomics_matrix_focus.csv"
    mat_f.to_csv(mat_f_path, index=False)
    plot_matrix(mat_f, tiers_f, EVIDENCE_LAYERS_FOCUS, f"{model_slug} top-25 multi-omics (focus)", results_dir / f"btla_tf_{model_slug}_top25_multiomics_matrix_focus.png")
    print(f"Wrote {mat_path} and focus matrix under {results_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--out-root", type=Path, default=JEPA_ROOT / "BTLA-embedding")
    args = ap.parse_args()
    run_track(args.model_slug, args.out_root)


if __name__ == "__main__":
    main()
