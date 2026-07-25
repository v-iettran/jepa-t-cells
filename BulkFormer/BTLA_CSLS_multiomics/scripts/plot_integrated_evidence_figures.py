#!/usr/bin/env python3
"""Publication-ready integrated evidence figures (GENIE3 + GREmLN top-25).

Combines model recovery rank, CD4 CRISPRi (either timeframe), Paperclip literature,
and focused multi-omics layers into one chart per model.

Outputs (results/btla_csls_multiomics/):
  - fig_genie3_integrated_evidence.png / .pdf
  - fig_gremln_integrated_evidence.png / .pdf
  - fig_genie3_integrated_evidence_table.csv
  - fig_gremln_integrated_evidence_table.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import h5py
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

# ---------------------------------------------------------------------------
# Paths & constants (mirrors 08b / 08e / 08f)
# ---------------------------------------------------------------------------

def find_repo_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "results").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root")


ROOT = find_repo_root(Path(__file__).resolve().parent)
RESULTS = ROOT / "results" / "btla_csls_multiomics"
DE_STATS_H5AD = ROOT / "data" / "raw" / "cd4_perturb" / "GWCD4i.DE_stats.h5ad"
GENIE3_EDGES = ROOT / "runs/genie3_cd4/2026-05-28_cd4_perturb_4khvg_v01/grn_edges.tsv"
GREMLN_H5AD = ROOT / "runs/gremln_cd4_broad/2026-06-11_cd4_broad_750k_v01/gremln_gene_emb.h5ad"

DE_PADJ_THRESHOLD = 0.05
CSLS_K = 10
TOPN_NEIGHBOURS = 100
CRISPRI_FRAC_TIER = 0.20

JUDGE_COLORS = {
    "strong": "#2d6a4f",
    "moderate": "#95d5b2",
    "weak": "#ffd166",
    "no direct evidence found": "#e9ecef",
    "pending_review": "#dee2e6",
}
JUDGE_SHORT = {
    "strong": "strong",
    "moderate": "mod",
    "weak": "weak",
    "no direct evidence found": "none",
    "pending_review": "?",
}

OMICS_OVERALL_COLORS = {
    "strong": "#2d6a4f",
    "moderate": "#95d5b2",
    "weak": "#ffd166",
    "none": "#f8f9fa",
}

TIER_COLORS = {"A": "#1b4332", "B": "#40916c", "C": "#b7b7b7", "—": "#f8f9fa"}

LAYER_COLS = ["mRNA", "Protein", "Phospho", "TF act BTLA", "TF act TCR", "BIONIC"]


def _label_tier(label: str) -> str:
    s = str(label).strip()
    if not s or s in ("—", "nan"):
        return "none"
    if s.startswith("++"):
        return "strong"
    if s.startswith("·") or s.startswith("+"):
        return "moderate"
    if s == "ns":
        return "not_significant"
    if s == "hyp":
        return "hypothesis_only"
    return "none"


LAYER_TIER_COLORS = {
    "strong": "#2d6a4f",
    "moderate": "#95d5b2",
    "not_significant": "#e9ecef",
    "hypothesis_only": "#ffd166",
    "not_measured": "#f8f9fa",
    "none": "#ffffff",
}


# ---------------------------------------------------------------------------
# CRISPRi either-timeframe scoring (track-specific)
# ---------------------------------------------------------------------------

def load_seed_genes(results: Path) -> set[str]:
    deg = pd.read_csv(results / "btla_4h_deg_gene_level_table.csv")
    return set(deg.loc[deg["contrast_id"] == "BTLA_TCR_vs_TCR", "gene"].astype(str))


def btla_targets_from_grn(tfs: list[str], seed_panel: set[str]) -> dict[str, set[str]]:
    edges = pd.read_csv(GENIE3_EDGES, sep="\t")
    edges["regulator"] = edges["regulator"].astype(str)
    edges["target"] = edges["target"].astype(str)
    sub = edges[edges["regulator"].isin(tfs) & edges["target"].isin(seed_panel)]
    return {tf: set(g["target"].unique()) for tf, g in sub.groupby("regulator", sort=False)}


def load_gremln_embeddings():
    import anndata as ad

    g = ad.read_h5ad(GREMLN_H5AD)
    X = np.asarray(g.X, dtype=np.float64)
    hugo = g.obs["hugo"].astype(str).values
    seen, genes, rows = set(), [], []
    for i, sym in enumerate(hugo):
        if sym not in seen:
            seen.add(sym)
            genes.append(sym)
            rows.append(i)
    return genes, X[rows]


def csls_seed_targets(tfs: list[str], seed_panel: set[str]) -> dict[str, set[str]]:
    genes, X = load_gremln_embeddings()
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    Xn = X / norms
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    Sf = np.where(np.isfinite(S), S, -np.inf)
    rk = np.sort(Sf, axis=1)[:, -CSLS_K:].mean(axis=1)
    S_csls = 2 * S - rk[:, None] - rk[None, :]
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    seed_in = seed_panel & set(genes)
    out: dict[str, set[str]] = {}
    G = len(genes)
    for tf in tfs:
        if tf not in gene_to_idx:
            out[tf] = set()
            continue
        i = gene_to_idx[tf]
        nn = np.argpartition(-S_csls[i], min(TOPN_NEIGHBOURS, G - 1))[:TOPN_NEIGHBOURS]
        out[tf] = {genes[j] for j in nn} & seed_in
    return out


def de_either_by_tf(tfs: list[str]) -> tuple[dict[str, set[str]], dict[str, bool], dict[str, bool]]:
    de = ad.read_h5ad(DE_STATS_H5AD, backed="r")
    de_obs = de.obs.reset_index(drop=True)
    gene_names = de.var["gene_name"].astype(str).values

    def arm_de(condition: str) -> tuple[dict[str, set[str]], dict[str, bool]]:
        mask = (
            (de_obs["culture_condition"].astype(str) == condition)
            & (de_obs["target_contrast_gene_name"].astype(str).isin(tfs))
        )
        row_idx = np.where(mask.values)[0]
        order = np.argsort(row_idx)
        sorted_idx = row_idx[order]
        inv_order = np.argsort(order)
        with h5py.File(DE_STATS_H5AD, "r") as f:
            adjp = f["layers/adj_p_value"][sorted_idx, :][inv_order]
        arm_tf = de_obs.loc[row_idx, "target_contrast_gene_name"].astype(str).values
        tf_to_pos = {tf: pos for pos, tf in enumerate(arm_tf)}
        de_by_tf: dict[str, set[str]] = {}
        present: dict[str, bool] = {}
        for tf in tfs:
            if tf not in tf_to_pos:
                present[tf] = False
                continue
            present[tf] = True
            pos = tf_to_pos[tf]
            hit = np.isfinite(adjp[pos, :]) & (adjp[pos, :] < DE_PADJ_THRESHOLD)
            de_by_tf[tf] = set(gene_names[hit])
        return de_by_tf, present

    de8, pres8 = arm_de("Stim8hr")
    de48, pres48 = arm_de("Stim48hr")
    either: dict[str, set[str]] = {}
    for tf in tfs:
        either[tf] = de8.get(tf, set()) | de48.get(tf, set())
    return either, pres8, pres48


def score_either(pred: dict[str, set[str]], de_either: dict[str, set[str]], tfs: list[str]) -> pd.DataFrame:
    rows = []
    for tf in tfs:
        p = pred.get(tf, set())
        de = de_either.get(tf, set())
        n_pred = len(p)
        if n_pred == 0:
            rows.append({"TF": tf, "crispri_n_pred": 0, "crispri_n_conf": np.nan, "crispri_frac": np.nan})
            continue
        conf = p & de
        rows.append({
            "TF": tf,
            "crispri_n_pred": n_pred,
            "crispri_n_conf": len(conf),
            "crispri_frac": len(conf) / n_pred,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Table assembly
# ---------------------------------------------------------------------------

def consensus_tier(lit: str, omics: str, crispri_frac: float) -> str:
    lit_ok = lit in ("strong", "moderate")
    om_ok = omics in ("strong", "moderate")
    cr_ok = pd.notna(crispri_frac) and crispri_frac >= CRISPRI_FRAC_TIER
    n = sum([lit_ok, om_ok, cr_ok])
    if n >= 3:
        return "A"
    if n == 2:
        return "B"
    return "C"


def build_model_table(
    model: str,
    rank_csv: Path,
    rank_col: str,
    score_col: str,
    focus_csv: Path,
    paperclip_csv: Path,
    crispri_csv: Path,
    pred_by_tf: dict[str, set[str]],
    de_either: dict[str, set[str]],
    arm8: dict[str, bool],
    arm48: dict[str, bool],
    kd: dict[str, bool],
) -> pd.DataFrame:
    rank_df = pd.read_csv(rank_csv).sort_values(rank_col)
    focus = pd.read_csv(focus_csv).drop(columns=["rank", "score", "seed"], errors="ignore")
    pc = pd.read_csv(paperclip_csv)
    nb08f = pd.read_csv(crispri_csv)

    crispri = score_either(pred_by_tf, de_either, rank_df["gene"].astype(str).tolist())
    crispri = crispri.merge(
        nb08f[["TF", "ontarget_kd_significant", "n_cells_target"]],
        on="TF", how="left",
    )
    crispri["crispri_arm_8hr"] = crispri["TF"].map(arm8)
    crispri["crispri_arm_48hr"] = crispri["TF"].map(arm48)

    df = rank_df.rename(columns={"gene": "TF"}).merge(focus, on="TF", how="left")
    df = df.merge(
        pc[["TF", "paperclip_summary_judgement", "paperclip_direction"]],
        on="TF", how="left",
    )
    df = df.merge(crispri, on="TF", how="left")
    df["model"] = model
    df["display_rank"] = df[rank_col]
    df["display_score"] = df[score_col]
    df["consensus_tier"] = df.apply(
        lambda r: consensus_tier(
            str(r.get("paperclip_summary_judgement", "")),
            str(r.get("overall", "none")),
            r.get("crispri_frac"),
        ),
        axis=1,
    )
    df["qc_flag"] = df.apply(
        lambda r: "no_arm" if not (r.get("crispri_arm_8hr") or r.get("crispri_arm_48hr"))
        else ("kd_fail" if r.get("ontarget_kd_significant") is False else ""),
        axis=1,
    )
    return df.sort_values(rank_col)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_integrated_figure(df: pd.DataFrame, model: str, score_label: str, out_base: Path, root: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 10,
        "axes.labelsize": 8,
    })

    n = len(df)
    n_omics = len(LAYER_COLS)
    fig_w = 11.0
    fig_h = max(5.5, n * 0.28 + 1.8)
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")

    width_ratios = [1.4, 0.85, 0.38, *([0.40] * n_omics), 0.42, 0.30]
    gs = gridspec.GridSpec(
        nrows=1, ncols=len(width_ratios),
        width_ratios=width_ratios,
        wspace=0.06,
        left=0.20, right=0.99, top=0.86, bottom=0.14,
    )

    ax_tf = fig.add_subplot(gs[0, 0])
    ax_cr = fig.add_subplot(gs[0, 1], sharey=ax_tf)
    ax_lit = fig.add_subplot(gs[0, 2], sharey=ax_tf)
    ax_omics = [fig.add_subplot(gs[0, 3 + j], sharey=ax_tf) for j in range(n_omics)]
    ax_ov = fig.add_subplot(gs[0, 3 + n_omics], sharey=ax_tf)
    ax_tier = fig.add_subplot(gs[0, 4 + n_omics], sharey=ax_tf)

    y = np.arange(n)

    # --- TF labels ---
    ax_tf.set_xlim(0, 1)
    ax_tf.set_ylim(-0.5, n - 0.5)
    ax_tf.invert_yaxis()
    ax_tf.axis("off")
    for i, row in df.iterrows():
        idx = list(df.index).index(i)
        seed = "★" if row.get("seed") or row.get("is_BTLA_vs_TCR_seed") else " "
        qc = row.get("qc_flag", "")
        qc_mark = "†" if qc == "kd_fail" else ("—" if qc == "no_arm" else " ")
        rank = int(row["display_rank"]) if pd.notna(row["display_rank"]) else "?"
        score = row["display_score"]
        if model in ("GREmLN", "BulkFormer"):
            score_txt = f"FE={score:.2f}"
        else:
            score_txt = f"{score:.3f}"
        label = f"{seed}{qc_mark} {row['TF']:<8s} #{rank:<2d} {score_txt}"
        weight = "bold" if row["consensus_tier"] == "A" else "normal"
        ax_tf.text(1.0, idx, label, ha="right", va="center", fontsize=7.5, family="monospace", fontweight=weight)

    # --- CRISPRi bars ---
    ax_cr.set_xlim(0, 1.05)
    ax_cr.set_ylim(-0.5, n - 0.5)
    ax_cr.invert_yaxis()
    ax_cr.set_title("CD4 CRISPRi\n(Stim8hr∪48hr)", fontsize=8, pad=6)
    ax_cr.set_xlabel("confirmed / predicted", fontsize=7)
    ax_cr.axvline(CRISPRI_FRAC_TIER, color="#adb5bd", linewidth=0.8, linestyle="--", zorder=0)
    for idx, (_, row) in enumerate(df.iterrows()):
        frac = row.get("crispri_frac")
        n_pred = row.get("crispri_n_pred", 0)
        n_conf = row.get("crispri_n_conf")
        if pd.isna(frac) or n_pred == 0 or row.get("qc_flag") == "no_arm":
            ax_cr.barh(idx, 0.01, height=0.55, color="#dee2e6", edgecolor="none")
            ax_cr.text(0.02, idx, "n/a", va="center", fontsize=6, color="#6c757d")
            continue
        color = "#2166ac" if frac >= CRISPRI_FRAC_TIER else "#92c5de"
        if row.get("qc_flag") == "kd_fail":
            color = "#d8bfd8"
        ax_cr.barh(idx, min(float(frac), 1.0), height=0.55, color=color, edgecolor="none")
        ax_cr.text(min(float(frac) + 0.02, 0.95), idx, f"{int(n_conf)}/{int(n_pred)}", va="center", fontsize=6)
    ax_cr.set_yticks([])
    for spine in ax_cr.spines.values():
        spine.set_visible(False)

    # --- Literature ---
    ax_lit.set_xlim(0, 1)
    ax_lit.set_ylim(-0.5, n - 0.5)
    ax_lit.invert_yaxis()
    ax_lit.set_title("Lit.", fontsize=8, pad=6)
    ax_lit.axis("off")
    for idx, (_, row) in enumerate(df.iterrows()):
        j = str(row.get("paperclip_summary_judgement", "pending_review"))
        color = JUDGE_COLORS.get(j, "#cccccc")
        ax_lit.add_patch(plt.Rectangle((0.05, idx - 0.35), 0.9, 0.7, facecolor=color, edgecolor="#dee2e6", linewidth=0.5))
        ax_lit.text(0.5, idx, JUDGE_SHORT.get(j, "?"), ha="center", va="center", fontsize=6)

    # --- Multi-omics layers ---
    for j, col in enumerate(LAYER_COLS):
        ax = ax_omics[j]
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, n - 0.5)
        ax.invert_yaxis()
        ax.set_title(col.replace(" ", "\n"), fontsize=7, pad=4)
        ax.axis("off")
        for idx, (_, row) in enumerate(df.iterrows()):
            label = str(row.get(col, "—"))
            tier = _label_tier(label)
            color = LAYER_TIER_COLORS.get(tier, "#ffffff")
            ax.add_patch(plt.Rectangle((0.05, idx - 0.35), 0.9, 0.7, facecolor=color, edgecolor="#dee2e6", linewidth=0.5))
            show = label if len(label) <= 8 else label[:7] + "…"
            ax.text(0.5, idx, show, ha="center", va="center", fontsize=5.5, family="monospace")

    # --- Omics overall ---
    ax_ov.set_xlim(0, 1)
    ax_ov.set_ylim(-0.5, n - 0.5)
    ax_ov.invert_yaxis()
    ax_ov.set_title("Omics\noverall", fontsize=7, pad=4)
    ax_ov.axis("off")
    for idx, (_, row) in enumerate(df.iterrows()):
        ov = str(row.get("overall", "none"))
        color = OMICS_OVERALL_COLORS.get(ov, "#f8f9fa")
        ax_ov.add_patch(plt.Rectangle((0.05, idx - 0.35), 0.9, 0.7, facecolor=color, edgecolor="#dee2e6", linewidth=0.5))
        ax_ov.text(0.5, idx, ov[:4], ha="center", va="center", fontsize=6)

    # --- Consensus tier ---
    ax_tier.set_xlim(0, 1)
    ax_tier.set_ylim(-0.5, n - 0.5)
    ax_tier.invert_yaxis()
    ax_tier.set_title("Tier", fontsize=8, pad=6)
    ax_tier.axis("off")
    for idx, (_, row) in enumerate(df.iterrows()):
        tier = row["consensus_tier"]
        color = TIER_COLORS.get(tier, "#f8f9fa")
        ax_tier.add_patch(plt.Rectangle((0.05, idx - 0.35), 0.9, 0.7, facecolor=color, edgecolor="#dee2e6", linewidth=0.5))
        ax_tier.text(0.5, idx, tier, ha="center", va="center", fontsize=8, color="white" if tier in ("A", "B") else "#495057", fontweight="bold")

    title = (
        f"{model} top-25 — BTLA_TCR_vs_TCR recovery with independent evidence layers\n"
        f"CD4 CRISPRi: predicted BTLA-vs-TCR seed targets DE after TF knockdown (adj p < {DE_PADJ_THRESHOLD:g}, Stim8hr or Stim48hr)"
    )
    fig.suptitle(title, fontsize=10, fontweight="bold", y=0.97)

    # Legend
    legend_y = 0.02
    handles = [
        mpatches.Patch(color="#2166ac", label=f"CRISPRi ≥{CRISPRI_FRAC_TIER:.0%} confirmed"),
        mpatches.Patch(color="#92c5de", label="CRISPRi <20%"),
        mpatches.Patch(color="#d8bfd8", label="† on-target KD not significant"),
        mpatches.Patch(color=TIER_COLORS["A"], label="Tier A (lit + omics + CRISPRi)"),
        mpatches.Patch(color=TIER_COLORS["B"], label="Tier B (2/3 layers)"),
        mpatches.Patch(color=JUDGE_COLORS["strong"], label="Lit. strong"),
        mpatches.Patch(color=JUDGE_COLORS["moderate"], label="Lit. moderate"),
        mpatches.Patch(color=LAYER_TIER_COLORS["strong"], label="Omics strong (++… )"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.55, 0.0))

    note = "★ BTLA_TCR_vs_TCR seed TF  |  † failed on-target KD QC  |  — no CRISPRi arm  |  Tier: A=all three layers pass thresholds"
    fig.text(0.22, 0.04, note, fontsize=6.5, color="#495057")

    for ext in ("png", "pdf"):
        path = out_base.with_suffix(f".{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white")
        print(f"Wrote {path.relative_to(root)}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Integrated evidence figures for GENIE3 and GREmLN top-25")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or find_repo_root(Path(__file__).resolve().parent)
    results = root / "results" / "btla_csls_multiomics"

    seed_genes = load_seed_genes(results)
    gre_rank = pd.read_csv(results / "btla_tf_gremln_top25.csv")
    gen_rank = pd.read_csv(results / "btla_tf_genie3_top25.csv")
    all_tfs = sorted(set(gre_rank["gene"].astype(str)) | set(gen_rank["gene"].astype(str)))

    print("Loading CD4 CRISPRi DE (either timeframe) …")
    de_either, arm8, arm48 = de_either_by_tf(all_tfs)
    nb08f = pd.read_csv(results / "nb08f_csls_top25_crispri_confirmation.csv")
    kd = dict(zip(nb08f["TF"].astype(str), nb08f["ontarget_kd_significant"]))

    print("Building GENIE3 predicted target sets …")
    gen_pred = btla_targets_from_grn(gen_rank["gene"].astype(str).tolist(), seed_genes)
    gen_df = build_model_table(
        "GENIE3",
        results / "btla_tf_genie3_top25.csv",
        "genie3_rank", "genie3_score",
        results / "btla_tf_genie3_top25_multiomics_matrix_focus.csv",
        results / "btla_tf_genie3_top25_paperclip.csv",
        results / "nb08f_csls_top25_crispri_confirmation.csv",
        gen_pred, de_either, arm8, arm48, kd,
    )
    gen_table_path = results / "fig_genie3_integrated_evidence_table.csv"
    gen_df.to_csv(gen_table_path, index=False)
    print(f"Wrote {gen_table_path.relative_to(root)}")
    plot_integrated_figure(gen_df, "GENIE3", "score", results / "fig_genie3_integrated_evidence", root)

    print("Building GREmLN CSLS predicted target sets …")
    gre_pred = csls_seed_targets(gre_rank["gene"].astype(str).tolist(), seed_genes)
    gre_df = build_model_table(
        "GREmLN",
        results / "btla_tf_gremln_top25.csv",
        "gremln_csls_rank", "fold_enrichment",
        results / "btla_tf_gremln_top25_multiomics_matrix_focus.csv",
        results / "btla_tf_gremln_top25_paperclip.csv",
        results / "nb08f_csls_top25_crispri_confirmation.csv",
        gre_pred, de_either, arm8, arm48, kd,
    )
    gre_table_path = results / "fig_gremln_integrated_evidence_table.csv"
    gre_df.to_csv(gre_table_path, index=False)
    print(f"Wrote {gre_table_path.relative_to(root)}")
    plot_integrated_figure(gre_df, "GREmLN", "FE", results / "fig_gremln_integrated_evidence", root)

    print("\n=== Tier A candidates ===")
    for model, sub in [("GENIE3", gen_df), ("GREmLN", gre_df)]:
        a = sub[sub["consensus_tier"] == "A"]["TF"].tolist()
        print(f"  {model}: {a if a else '(none)'}")


if __name__ == "__main__":
    main()
