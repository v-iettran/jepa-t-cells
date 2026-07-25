#!/usr/bin/env python3
"""Generate NB-05 notebook (05_cd4_crispri_target_confirmation.ipynb)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/Benchmark_BTLA_TF_Recovery/05_cd4_crispri_target_confirmation.ipynb"


def md(src: str, cell_id: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str, cell_id: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


cells = [
    md(
        """# Benchmark 05 — CD4 CRISPRi target confirmation (36 strong TFs)

**Causal internal validation:** for each **36 NB-04 strong TF**, compare model-predicted BTLA-DEG targets against genes DE after TF knockdown in CD4 Perturb-seq CRISPRi.

**Primary track (Option A):** each TF is scored on the prediction set from the pipeline that qualified it for the 36 list:

| model_source | Primary predicted set | CRISPRi context |
| --- | --- | --- |
| GENIE3 CD4 | CD4 `grn_edges` BTLA-DEG targets | matched |
| GENIE3 CD4/GENIE3 CD8 | CD4 `grn_edges` (Stim8hr-matched) | matched |
| GENIE3 CD8 | CD8 GENIE3 graph (4k or 250k — whichever made them strong) | cross-context* |
| GREmLN | cap-100 cosine>0.9 BTLA-DEG neighbours | matched |

*CD8-only TFs are validated against CD4 knockdown DE; interpret as cross-context.

**Confirmation rule:** `Stim8hr` arm, **`adj_p_value < 0.05`** (`GWCD4i.DE_stats.h5ad`, h5py layer read).

**Headline score:** `primary_n_confirmed / primary_n_predicted` (+ hypergeometric enrichment).

**Outputs:** `results/nb05_crispri_target_confirmation_36.csv`, `results/nb05_crispri_confirmation_chart.png`.
""",
        "nb05-title",
    ),
    code(
        """## Setup
from pathlib import Path
import sys

import anndata as ad
import h5py
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

def _find_root(start: Path) -> Path:
    start = Path(start).resolve()
    for c in [start, *start.parents]:
        if (c / "results").is_dir() and (c / "notebooks").is_dir():
            return c
    return start

ROOT = _find_root(Path.cwd())
RES = ROOT / "results"
CD4_RAW = ROOT / "data" / "raw" / "cd4_perturb"
DE_STATS_H5AD = CD4_RAW / "GWCD4i.DE_stats.h5ad"
NB04_CSV = RES / "nb04_final_36_tf_combined.csv"
GREMLN_CAP100_CSV = RES / "gremln_tf_recovery_cos_gt_0_9_cap100.csv"

CD4_GRN = ROOT / "runs" / "genie3_cd4" / (ROOT / "runs" / "genie3_cd4" / "LAST_RUN_ID.txt").read_text().strip() / "grn_edges.tsv"
CD8_GRN_4K = ROOT / "runs" / "genie3" / "2026-02-28_cd8atlas_v01" / "grn_edges.tsv"
CD8_GRN_250K = (
    ROOT / "runs" / "scenic_full_genes" / "2026-03-28_scenic_full_genes_v02"
    / "scenic_work" / "scenic_adjacencies.tsv"
)
CD8_CAND = {
    "4k": RES / "tf_recovery_simple_candidates_cd8_4k.csv",
    "250k": RES / "tf_recovery_simple_candidates_cd8_250k.csv",
}

VALIDATION_COND = "Stim8hr"
DE_PADJ_THRESHOLD = 0.05
OUT_CSV = RES / "nb05_crispri_target_confirmation_36.csv"
OUT_PNG = RES / "nb05_crispri_confirmation_chart.png"
OUT_PNG_EITHER = RES / "nb05_crispri_confirmation_chart_either.png"

sys.path.insert(0, str(ROOT / "src"))
from tcell.benchmark import load_btla_vsUC_4h_degs

print(f"ROOT = {ROOT}")
print(f"CD4 GENIE3: {CD4_GRN.relative_to(ROOT)}")
""",
        "nb05-setup",
    ),
    code(
        """## Load 36 TFs + build all predicted target sets

nb04 = pd.read_csv(NB04_CSV)
tfs_36 = nb04["TF"].astype(str).tolist()
print(f"NB-04 strong TFs: {len(tfs_36)}")

deg_set = load_btla_vsUC_4h_degs(ROOT)
print(f"BTLA DEG panel: {len(deg_set)} genes")


def btla_targets_from_grn(path: Path, tfs: list[str]) -> dict[str, set[str]]:
    edges = pd.read_csv(path, sep="\\t")
    sub = edges[edges["regulator"].astype(str).isin(tfs)][["regulator", "target"]].astype(str)
    return {tf: (set(g["target"].unique()) & deg_set) for tf, g in sub.groupby("regulator", sort=False)}


genie3_cd4_by_tf = btla_targets_from_grn(CD4_GRN, tfs_36)
genie3_cd8_4k_by_tf = btla_targets_from_grn(CD8_GRN_4K, tfs_36)
genie3_cd8_250k_by_tf = btla_targets_from_grn(CD8_GRN_250K, tfs_36)


def parse_gremln_deg_neighbours(s) -> set[str]:
    if pd.isna(s) or not str(s).strip():
        return set()
    return {p.split("(")[0].strip() for p in str(s).split(" | ")}


gremln_cap = pd.read_csv(GREMLN_CAP100_CSV)
gremln_by_tf = {
    str(row["TF"]): parse_gremln_deg_neighbours(row.get("top_btla_deg_neighbours"))
    for _, row in gremln_cap.iterrows()
}

cd8_cands = {tag: pd.read_csv(path) for tag, path in CD8_CAND.items()}


def pick_cd8_graph_tag(tf: str) -> str | None:
    \"\"\"Return '4k' or '250k' — the CD8 graph where TF is a strong candidate (NB-04 scope).\"\"\"
    hits = {}
    for tag, cand in cd8_cands.items():
        row = cand[cand["TF"].astype(str) == tf]
        if len(row) and row["candidate_tier"].iloc[0] == "strong_candidate":
            hits[tag] = float(row["odds_ratio"].iloc[0])
    if not hits:
        return None
    return max(hits, key=hits.get)


def assign_primary(tf: str, model_source: str) -> tuple[str, set[str], str, bool]:
    \"\"\"primary_track label, predicted gene set, source description, crispri_context_matched.\"\"\"
    if model_source == "GREmLN":
        pred = gremln_by_tf.get(tf, set())
        return "GREmLN", pred, "GREmLN cap-100 BTLA-DEG neighbours", True
    if model_source in ("GENIE3 CD4", "GENIE3 CD4/GENIE3 CD8"):
        pred = genie3_cd4_by_tf.get(tf, set())
        return "GENIE3 CD4", pred, "CD4 grn_edges BTLA-DEG targets", True
    if model_source == "GENIE3 CD8":
        tag = pick_cd8_graph_tag(tf)
        if tag == "4k":
            pred = genie3_cd8_4k_by_tf.get(tf, set())
            return "GENIE3 CD8 (4k)", pred, "CD8 4k-HVG grn_edges BTLA-DEG targets", False
        if tag == "250k":
            pred = genie3_cd8_250k_by_tf.get(tf, set())
            return "GENIE3 CD8 (250k)", pred, "CD8 250k SCENIC adjacencies BTLA-DEG targets", False
        return "GENIE3 CD8", set(), "CD8 graph (not strong in 4k/250k)", False
    raise ValueError(f"Unknown model_source for {tf}: {model_source}")


primary_by_tf = {tf: assign_primary(tf, nb04.loc[nb04["TF"] == tf, "model_source"].iloc[0]) for tf in tfs_36}

# Audit: primary predicted counts vs NB-04 qualifying counts
audit_rows = []
for tf in tfs_36:
    track, pred, src, matched = primary_by_tf[tf]
    audit_rows.append({"TF": tf, "primary_track": track, "primary_n_predicted": len(pred) if pred else 0, "crispri_context_matched": matched})
audit = pd.DataFrame(audit_rows)
print(audit.groupby("primary_track")["primary_n_predicted"].agg(["count", "min", "median", "max"]))
print(f"\\nPrimary track ≥5 predicted: {(audit['primary_n_predicted'] >= 5).sum()}/36")
low = audit[audit["primary_n_predicted"] < 5]
if len(low):
    print("TFs with primary_n_predicted < 5:")
    print(low.merge(nb04[["TF", "model_source"]], on="TF").to_string(index=False))
""",
        "nb05-predicted",
    ),
    code(
        """## CRISPRi lookup + score (all tracks + primary headline)

if "nb04" not in dir():
    nb04 = pd.read_csv(NB04_CSV)
if "tfs_36" not in dir():
    tfs_36 = nb04["TF"].astype(str).tolist()
if "deg_set" not in dir():
    deg_set = load_btla_vsUC_4h_degs(ROOT)
if "genie3_cd4_by_tf" not in dir():
    genie3_cd4_by_tf = btla_targets_from_grn(CD4_GRN, tfs_36)
    genie3_cd8_4k_by_tf = btla_targets_from_grn(CD8_GRN_4K, tfs_36)
    genie3_cd8_250k_by_tf = btla_targets_from_grn(CD8_GRN_250K, tfs_36)
    gremln_cap = pd.read_csv(GREMLN_CAP100_CSV)
    gremln_by_tf = {
        str(row["TF"]): parse_gremln_deg_neighbours(row.get("top_btla_deg_neighbours"))
        for _, row in gremln_cap.iterrows()
    }
    cd8_cands = {tag: pd.read_csv(path) for tag, path in CD8_CAND.items()}
    primary_by_tf = {
        tf: assign_primary(tf, nb04.loc[nb04["TF"] == tf, "model_source"].iloc[0])
        for tf in tfs_36
    }

if not DE_STATS_H5AD.exists():
    raise FileNotFoundError(f"{DE_STATS_H5AD} not found — run scripts/download_cd4_tier_b.sh")

de = ad.read_h5ad(DE_STATS_H5AD, backed="r")
de_obs = de.obs.reset_index(drop=True)
de_gene_names = de.var["gene_name"].astype(str).values
n_measured = len(de_gene_names)

arm_mask = (
    (de_obs["culture_condition"].astype(str) == VALIDATION_COND)
    & (de_obs["target_contrast_gene_name"].astype(str).isin(tfs_36))
)
row_idx = np.where(arm_mask.values)[0]
order = np.argsort(row_idx)
sorted_idx = row_idx[order]
inv_order = np.argsort(order)
with h5py.File(DE_STATS_H5AD, "r") as f:
    adjp_mat = f["layers/adj_p_value"][sorted_idx, :][inv_order]
    logfc_mat = f["layers/log_fc"][sorted_idx, :][inv_order]

arm_tf = de_obs.loc[row_idx, "target_contrast_gene_name"].astype(str).values
arm_cells = de_obs.loc[row_idx, "n_cells_target"].values
arm_otsig = de_obs.loc[row_idx, "ontarget_significant"].values
tf_to_pos = {tf: pos for pos, tf in enumerate(arm_tf)}

print(f"Measured genes: {n_measured:,} | Stim8hr arms: {len(row_idx)}/36")


def hypergeom_enrichment(k: int, n: int, K: int, M: int) -> tuple[float, float]:
    if n <= 0 or K <= 0 or k <= 0:
        return float("nan"), float("nan")
    p = float(hypergeom.sf(k - 1, M, K, n))
    a, b = k, n - k
    c, d = K - k, M - K - (n - k)
    if min(a, b, c, d) <= 0:
        or_val = float("inf") if k > 0 else float("nan")
    else:
        or_val = (a / b) / (c / d)
    return p, or_val


def _pipe_join(genes: set[str]) -> str:
    return "|".join(sorted(genes))


def score_track(pred: set[str], de_genes: set[str], n_de: int) -> dict:
    n_pred = len(pred)
    if n_pred == 0:
        return {
            "n_predicted": np.nan,
            "n_confirmed": np.nan,
            "frac_confirmed": np.nan,
            "hypergeom_p": np.nan,
            "enrichment_odds_ratio": np.nan,
            "targets_confirmed": "",
        }
    conf = pred & de_genes
    k = len(conf)
    hp, hor = hypergeom_enrichment(k, n_pred, n_de, n_measured)
    return {
        "n_predicted": n_pred,
        "n_confirmed": k,
        "frac_confirmed": k / n_pred,
        "hypergeom_p": hp,
        "enrichment_odds_ratio": hor,
        "targets_confirmed": _pipe_join(conf) if conf else "",
    }


rows = []
for tf in tfs_36:
    track, primary_pred, primary_src, context_matched = primary_by_tf[tf]
    g4 = genie3_cd4_by_tf.get(tf, set())
    g8_4k = genie3_cd8_4k_by_tf.get(tf, set())
    g8_250k = genie3_cd8_250k_by_tf.get(tf, set())
    gr = gremln_by_tf.get(tf, set())

    row = {
        "TF": tf,
        "primary_track": track,
        "primary_predicted_source": primary_src,
        "crispri_context_matched": context_matched,
        "genie3_cd4_n_predicted": len(g4) if g4 else np.nan,
        "genie3_cd8_4k_n_predicted": len(g8_4k) if g8_4k else np.nan,
        "genie3_cd8_250k_n_predicted": len(g8_250k) if g8_250k else np.nan,
        "gremln_n_btla_deg_neighbours_predicted": len(gr) if gr else np.nan,
    }

    if tf not in tf_to_pos:
        row.update({
            "crispri_arm_present": False,
            "ontarget_kd_significant": np.nan,
            "n_cells_target": np.nan,
            "n_de_genes_crispri": np.nan,
            "n_btla_degs_in_crispri": np.nan,
            "primary_n_predicted": len(primary_pred) if primary_pred else np.nan,
        })
        rows.append(row)
        continue

    arm_pos = tf_to_pos[tf]
    padj_k = adjp_mat[arm_pos, :]
    logfc_k = logfc_mat[arm_pos, :]
    de_hit = np.isfinite(padj_k) & (padj_k < DE_PADJ_THRESHOLD)
    de_genes = set(de_gene_names[de_hit])
    n_de = int(de_hit.sum())

    primary_sc = score_track(primary_pred, de_genes, n_de)
    cd4_sc = score_track(g4, de_genes, n_de)
    gr_sc = score_track(gr, de_genes, n_de)

    g3_up = g3_down = 0
    if primary_pred:
        conf_primary = primary_pred & de_genes
        for gi, g in enumerate(de_gene_names):
            if g in conf_primary and np.isfinite(logfc_k[gi]):
                if logfc_k[gi] > 0:
                    g3_up += 1
                elif logfc_k[gi] < 0:
                    g3_down += 1

    row.update({
        "crispri_arm_present": True,
        "ontarget_kd_significant": bool(arm_otsig[arm_pos]),
        "n_cells_target": int(arm_cells[arm_pos]) if not pd.isna(arm_cells[arm_pos]) else np.nan,
        "n_de_genes_crispri": n_de,
        "n_btla_degs_in_crispri": len(de_genes & deg_set),
        "primary_n_predicted": primary_sc["n_predicted"],
        "primary_n_confirmed": primary_sc["n_confirmed"],
        "primary_frac_confirmed": primary_sc["frac_confirmed"],
        "primary_hypergeom_p": primary_sc["hypergeom_p"],
        "primary_enrichment_odds_ratio": primary_sc["enrichment_odds_ratio"],
        "primary_targets_confirmed": primary_sc["targets_confirmed"],
        "primary_n_confirmed_up": g3_up if primary_pred else np.nan,
        "primary_n_confirmed_down": g3_down if primary_pred else np.nan,
        "genie3_cd4_n_confirmed": cd4_sc["n_confirmed"],
        "genie3_cd4_frac_confirmed": cd4_sc["frac_confirmed"],
        "genie3_cd4_hypergeom_p": cd4_sc["hypergeom_p"],
        "genie3_cd4_targets_confirmed": cd4_sc["targets_confirmed"],
        "gremln_n_neighbours_confirmed": gr_sc["n_confirmed"],
        "gremln_frac_neighbours_confirmed": gr_sc["frac_confirmed"],
        "gremln_hypergeom_p": gr_sc["hypergeom_p"],
        "gremln_neighbours_confirmed": gr_sc["targets_confirmed"],
    })
    rows.append(row)

scores = pd.DataFrame(rows)
merge_cols = [
    "TF", "model_source", "model_support_count", "best_or", "paperclip_summary_judgement",
    "crispri_validation_label",
]
out = nb04[merge_cols].merge(scores, on="TF", how="left")
out = out.set_index("TF").loc[tfs_36].reset_index()

headline = [
    "TF", "model_source", "best_or", "paperclip_summary_judgement",
    "primary_track", "primary_predicted_source", "crispri_context_matched",
    "crispri_arm_present", "ontarget_kd_significant",
    "primary_n_predicted", "primary_n_confirmed", "primary_frac_confirmed",
    "primary_hypergeom_p", "primary_enrichment_odds_ratio", "primary_targets_confirmed",
]
extra = [c for c in out.columns if c not in headline]
out = out[headline + extra]

out.to_csv(OUT_CSV, index=False)
print(f"Wrote {OUT_CSV.relative_to(ROOT)}  ({len(out)} rows)")
print(f"CRISPRi arms: {int(out['crispri_arm_present'].fillna(False).sum())}/36")
egr2 = out.loc[out["TF"] == "EGR2"].iloc[0]
print(
    f"EGR2 primary ({egr2['primary_track']}): "
    f"{egr2['primary_n_confirmed']:.0f}/{egr2['primary_n_predicted']:.0f} confirmed"
)
rorc = out.loc[out["TF"] == "RORC"].iloc[0]
print(
    f"RORC primary ({rorc['primary_track']}): "
    f"{rorc['primary_n_confirmed']:.0f}/{rorc['primary_n_predicted']:.0f} confirmed"
)
""",
        "nb05-score",
    ),
    code(
        """## Summary tables

if "out" not in dir():
    out = pd.read_csv(OUT_CSV)

scorable = out[out["crispri_arm_present"] == True].copy()
print(f"Scorable (Stim8hr arm present): {len(scorable)}")

print("\\n--- Mean primary confirmation fraction by primary_track ---")
display(
    scorable.groupby("primary_track")["primary_frac_confirmed"]
    .agg(["count", "mean", "median"])
    .sort_values("mean", ascending=False)
)

print("\\n--- Mean primary confirmation fraction by model_source ---")
display(
    scorable.groupby("model_source")["primary_frac_confirmed"]
    .agg(["count", "mean", "median"])
    .sort_values("mean", ascending=False)
)

kd_only = scorable[scorable["ontarget_kd_significant"] == True]
print(
    f"\\nKD-filtered ({len(kd_only)} TFs): mean primary_frac = "
    f"{kd_only['primary_frac_confirmed'].mean():.3f} | all-arms: "
    f"{scorable['primary_frac_confirmed'].mean():.3f}"
)

view = scorable.sort_values("primary_frac_confirmed", ascending=False)[
    ["TF", "model_source", "primary_track", "primary_n_predicted",
     "primary_n_confirmed", "primary_frac_confirmed", "primary_hypergeom_p",
     "crispri_context_matched", "ontarget_kd_significant"]
]
display(view.head(15))
""",
        "nb05-summary",
    ),
    code(
        """## Chart — primary-track confirmation fraction (36 TFs)

DE_CRITERION = f"Stim8hr CD4 CRISPRi knockdown; target DE if adj_p < {DE_PADJ_THRESHOLD:g}"

if "out" not in dir():
    out = pd.read_csv(OUT_CSV)

TRACK_SHORT = {
    "GENIE3 CD4": "G3-CD4",
    "GENIE3 CD8 (4k)": "G3-CD8-4k",
    "GENIE3 CD8 (250k)": "G3-CD8-250k",
    "GREmLN": "GREmLN",
}


def chart_label(r) -> str:
    if r.get("crispri_arm_present") is not True and r.get("crispri_arm_present") != 1:
        return "no CRISPRi arm"
    n_pred = r.get("primary_n_predicted")
    if pd.isna(n_pred) or n_pred == 0:
        ts = TRACK_SHORT.get(str(r.get("primary_track", "")), "")
        return f"no primary targets ({ts})".strip()
    n_conf = int(r["primary_n_confirmed"]) if pd.notna(r.get("primary_n_confirmed")) else 0
    ts = TRACK_SHORT.get(str(r.get("primary_track", "")), "")
    return f"{n_conf}/{int(n_pred)} ({ts})"


plot_df = out.copy()
plot_df["label"] = plot_df.apply(chart_label, axis=1)
plot_df["frac_plot"] = plot_df["primary_frac_confirmed"].fillna(-0.02)

source_colors = {
    "GENIE3 CD4/GENIE3 CD8": "#2166ac",
    "GENIE3 CD4": "#4393c3",
    "GENIE3 CD8": "#92c5de",
    "GREmLN": "#d6604d",
}
plot_df = plot_df.sort_values("frac_plot", ascending=True)
colors = [source_colors.get(s, "#888888") for s in plot_df["model_source"]]

fig, ax = plt.subplots(figsize=(11, max(8, len(plot_df) * 0.28)))
y = np.arange(len(plot_df))
ax.barh(y, plot_df["frac_plot"], color=colors, edgecolor="none", height=0.7)
ax.set_yticks(y)
ax.set_yticklabels(plot_df["TF"])
ax.set_xlabel("Primary-track BTLA-DEG target confirmation fraction")
ax.set_title(
    "NB-05 — CD4 CRISPRi target confirmation (36 strong TFs)\\n"
    + DE_CRITERION,
    fontsize=11,
)
ax.axvline(0, color="0.5", linewidth=0.8)
for i, (_, r) in enumerate(plot_df.iterrows()):
    x = max(r["frac_plot"] + 0.01, 0.01) if r["frac_plot"] >= 0 else 0.01
    ax.text(min(x, 0.92), i, r["label"], va="center", fontsize=6.5)

# Cross-context marker for CD8-primary TFs
for i, (_, r) in enumerate(plot_df.iterrows()):
    if r.get("crispri_context_matched") is False or r.get("crispri_context_matched") == 0:
        ax.plot([], [], " ", label=None)  # no-op
        ax.text(-0.06, i, "*", transform=ax.get_yaxis_transform(), va="center", fontsize=9, color="#666")

patches = [mpatches.Patch(color=c, label=k) for k, c in source_colors.items()]
patches.append(mpatches.Patch(facecolor="none", edgecolor="none", label="* = CD8-primary (cross-context)"))
ax.legend(handles=patches, loc="lower right", fontsize=7, title="model_source")
fig.tight_layout()
fig.savefig(OUT_PNG, dpi=150)
plt.show()
print(f"Wrote {OUT_PNG.relative_to(ROOT)}")
""",
        "nb05-chart",
    ),
    code(
        """## Supplementary — Stim8hr vs Stim48hr (either-timeframe confirmation)

# Target confirmed if adj_p < 0.05 in Stim8hr OR Stim48hr knockdown arm.
# Headline primary_* columns (Stim8hr only) and chart are unchanged.

if "hypergeom_enrichment" not in dir():
    def hypergeom_enrichment(k: int, n: int, K: int, M: int) -> tuple[float, float]:
        if n <= 0 or K <= 0 or k <= 0:
            return float("nan"), float("nan")
        p = float(hypergeom.sf(k - 1, M, K, n))
        a, b = k, n - k
        c, d = K - k, M - K - (n - k)
        if min(a, b, c, d) <= 0:
            or_val = float("inf") if k > 0 else float("nan")
        else:
            or_val = (a / b) / (c / d)
        return p, or_val

if "_pipe_join" not in dir():
    def _pipe_join(genes: set[str]) -> str:
        return "|".join(sorted(genes))

STIM_CONDITIONS = ("Stim8hr", "Stim48hr")

if "out" not in dir():
    out = pd.read_csv(OUT_CSV)
if "nb04" not in dir():
    nb04 = pd.read_csv(NB04_CSV)
if "tfs_36" not in dir():
    tfs_36 = nb04["TF"].astype(str).tolist()
if "deg_set" not in dir():
    deg_set = load_btla_vsUC_4h_degs(ROOT)
if "primary_by_tf" not in dir():
    if "genie3_cd4_by_tf" not in dir():
        genie3_cd4_by_tf = btla_targets_from_grn(CD4_GRN, tfs_36)
        genie3_cd8_4k_by_tf = btla_targets_from_grn(CD8_GRN_4K, tfs_36)
        genie3_cd8_250k_by_tf = btla_targets_from_grn(CD8_GRN_250K, tfs_36)
        gremln_cap = pd.read_csv(GREMLN_CAP100_CSV)
        gremln_by_tf = {
            str(row["TF"]): parse_gremln_deg_neighbours(row.get("top_btla_deg_neighbours"))
            for _, row in gremln_cap.iterrows()
        }
        cd8_cands = {tag: pd.read_csv(path) for tag, path in CD8_CAND.items()}
    primary_by_tf = {
        tf: assign_primary(tf, nb04.loc[nb04["TF"] == tf, "model_source"].iloc[0])
        for tf in tfs_36
    }

if "de_gene_names" not in dir() or "n_measured" not in dir():
    de = ad.read_h5ad(DE_STATS_H5AD, backed="r")
    de_obs = de.obs.reset_index(drop=True)
    de_gene_names = de.var["gene_name"].astype(str).values
    n_measured = len(de_gene_names)
else:
    de = ad.read_h5ad(DE_STATS_H5AD, backed="r")
    de_obs = de.obs.reset_index(drop=True)


def de_genes_by_tf_for_condition(cond: str) -> tuple[dict[str, set[str]], dict[str, int], dict[str, bool]]:
    \"\"\"Return tf->DE gene set, tf->n_DE, tf->arm_present for one culture_condition.\"\"\"
    arm_mask = (
        (de_obs["culture_condition"].astype(str) == cond)
        & (de_obs["target_contrast_gene_name"].astype(str).isin(tfs_36))
    )
    row_idx = np.where(arm_mask.values)[0]
    if len(row_idx) == 0:
        return {}, {}, {}

    order = np.argsort(row_idx)
    sorted_idx = row_idx[order]
    inv_order = np.argsort(order)
    with h5py.File(DE_STATS_H5AD, "r") as f:
        adjp_mat = f["layers/adj_p_value"][sorted_idx, :][inv_order]

    arm_tf = de_obs.loc[row_idx, "target_contrast_gene_name"].astype(str).values
    tf_to_pos = {tf: pos for pos, tf in enumerate(arm_tf)}

    de_by_tf: dict[str, set[str]] = {}
    n_de_by_tf: dict[str, int] = {}
    arm_present: dict[str, bool] = {}
    for tf in tfs_36:
        if tf not in tf_to_pos:
            arm_present[tf] = False
            continue
        arm_present[tf] = True
        pos = tf_to_pos[tf]
        padj_k = adjp_mat[pos, :]
        de_hit = np.isfinite(padj_k) & (padj_k < DE_PADJ_THRESHOLD)
        de_by_tf[tf] = set(de_gene_names[de_hit])
        n_de_by_tf[tf] = int(de_hit.sum())
    return de_by_tf, n_de_by_tf, arm_present


de_by_cond: dict[str, dict[str, set[str]]] = {}
n_de_by_cond: dict[str, dict[str, int]] = {}
arm_by_cond: dict[str, dict[str, bool]] = {}
for cond in STIM_CONDITIONS:
    de_by_cond[cond], n_de_by_cond[cond], arm_by_cond[cond] = de_genes_by_tf_for_condition(cond)

dual_rows = []
for tf in tfs_36:
    _, primary_pred, _, _ = primary_by_tf[tf]
    n_pred = len(primary_pred) if primary_pred else np.nan

    row = {
        "TF": tf,
        "crispri_arm_present_48hr": arm_by_cond["Stim48hr"].get(tf, False),
    }

    if pd.isna(n_pred) or n_pred == 0:
        for suffix in ("8hr", "48hr", "either"):
            row[f"primary_n_confirmed_{suffix}"] = np.nan
            row[f"primary_frac_confirmed_{suffix}"] = np.nan
            row[f"primary_hypergeom_p_{suffix}"] = np.nan
            row[f"n_de_genes_crispri_{suffix}"] = np.nan
        row["primary_targets_confirmed_either"] = ""
        dual_rows.append(row)
        continue

    de8 = de_by_cond["Stim8hr"].get(tf, set()) if arm_by_cond["Stim8hr"].get(tf) else set()
    de48 = de_by_cond["Stim48hr"].get(tf, set()) if arm_by_cond["Stim48hr"].get(tf) else set()
    de_either = de8 | de48

    conf8 = primary_pred & de8
    conf48 = primary_pred & de48
    conf_either = primary_pred & de_either

    n_de8 = n_de_by_cond["Stim8hr"].get(tf, 0) if arm_by_cond["Stim8hr"].get(tf) else np.nan
    n_de48 = n_de_by_cond["Stim48hr"].get(tf, 0) if arm_by_cond["Stim48hr"].get(tf) else np.nan
    n_de_either = len(de_either) if (arm_by_cond["Stim8hr"].get(tf) or arm_by_cond["Stim48hr"].get(tf)) else np.nan

    hp8, _ = hypergeom_enrichment(len(conf8), int(n_pred), int(n_de8), n_measured) if pd.notna(n_de8) and n_de8 > 0 and len(conf8) > 0 else (np.nan, np.nan)
    hp48, _ = hypergeom_enrichment(len(conf48), int(n_pred), int(n_de48), n_measured) if pd.notna(n_de48) and n_de48 > 0 and len(conf48) > 0 else (np.nan, np.nan)
    hp_either, _ = hypergeom_enrichment(len(conf_either), int(n_pred), int(n_de_either), n_measured) if pd.notna(n_de_either) and n_de_either > 0 and len(conf_either) > 0 else (np.nan, np.nan)

    row.update({
        "n_de_genes_crispri_8hr": n_de8,
        "n_de_genes_crispri_48hr": n_de48,
        "n_de_genes_crispri_either": n_de_either,
        "primary_n_confirmed_8hr": len(conf8) if arm_by_cond["Stim8hr"].get(tf) else np.nan,
        "primary_frac_confirmed_8hr": (len(conf8) / n_pred) if arm_by_cond["Stim8hr"].get(tf) else np.nan,
        "primary_hypergeom_p_8hr": hp8,
        "primary_n_confirmed_48hr": len(conf48) if arm_by_cond["Stim48hr"].get(tf) else np.nan,
        "primary_frac_confirmed_48hr": (len(conf48) / n_pred) if arm_by_cond["Stim48hr"].get(tf) else np.nan,
        "primary_hypergeom_p_48hr": hp48,
        "primary_n_confirmed_either": len(conf_either) if pd.notna(n_de_either) else np.nan,
        "primary_frac_confirmed_either": (len(conf_either) / n_pred) if pd.notna(n_de_either) else np.nan,
        "primary_hypergeom_p_either": hp_either,
        "primary_targets_confirmed_either": _pipe_join(conf_either) if conf_either else "",
    })
    dual_rows.append(row)

dual = pd.DataFrame(dual_rows)
dual_cols = [c for c in dual.columns if c != "TF"]
out = out.drop(columns=[c for c in dual_cols if c in out.columns], errors="ignore")
out = out.merge(dual, on="TF", how="left")
out = out.set_index("TF").loc[tfs_36].reset_index()
out.to_csv(OUT_CSV, index=False)
print(f"Updated {OUT_CSV.relative_to(ROOT)} with Stim8hr/48hr/either columns")

scorable = out[out["crispri_arm_present"] == True].copy()
for label, col in [
    ("Stim8hr", "primary_n_confirmed_8hr"),
    ("Stim48hr", "primary_n_confirmed_48hr"),
    ("either", "primary_n_confirmed_either"),
]:
    n = int((scorable[col].fillna(0) > 0).sum())
    print(f"TFs with ≥1 primary target confirmed ({label}): {n}/{len(scorable)}")

print("\\n--- Mean primary_frac by timepoint (arm-present TFs) ---")
frac_summary = pd.DataFrame({
    "8hr": scorable["primary_frac_confirmed_8hr"].agg(["mean", "median"]),
    "48hr": scorable["primary_frac_confirmed_48hr"].agg(["mean", "median"]),
    "either": scorable["primary_frac_confirmed_either"].agg(["mean", "median"]),
}).T
display(frac_summary)

gained = scorable[
    scorable["primary_n_confirmed_either"].fillna(0) > scorable["primary_n_confirmed_8hr"].fillna(0)
].copy()
gained["delta_confirmed"] = gained["primary_n_confirmed_either"] - gained["primary_n_confirmed_8hr"]
print(f"\\nTFs with extra confirmations via 48hr (either > 8hr): {len(gained)}")
if len(gained):
    display(gained.sort_values("delta_confirmed", ascending=False)[
        ["TF", "primary_track", "primary_n_predicted",
         "primary_n_confirmed_8hr", "primary_n_confirmed_48hr", "primary_n_confirmed_either", "delta_confirmed"]
    ])
""",
        "nb05-dual-timepoint",
    ),
    code(
        """## Chart — either-timeframe confirmation (Stim8hr OR Stim48hr)

DE_CRITERION_EITHER = (
    f"Stim8hr or Stim48hr CD4 CRISPRi knockdown; target DE if adj_p < {DE_PADJ_THRESHOLD:g} in either arm"
)

if "out" not in dir():
    out = pd.read_csv(OUT_CSV)

TRACK_SHORT = {
    "GENIE3 CD4": "G3-CD4",
    "GENIE3 CD8 (4k)": "G3-CD8-4k",
    "GENIE3 CD8 (250k)": "G3-CD8-250k",
    "GREmLN": "GREmLN",
}


def chart_label_either(r) -> str:
    has_8 = r.get("crispri_arm_present") is True or r.get("crispri_arm_present") == 1
    has_48 = r.get("crispri_arm_present_48hr") is True or r.get("crispri_arm_present_48hr") == 1
    if not has_8 and not has_48:
        return "no CRISPRi arm"
    n_pred = r.get("primary_n_predicted")
    if pd.isna(n_pred) or n_pred == 0:
        ts = TRACK_SHORT.get(str(r.get("primary_track", "")), "")
        return f"no primary targets ({ts})".strip()
    n_conf = int(r["primary_n_confirmed_either"]) if pd.notna(r.get("primary_n_confirmed_either")) else 0
    ts = TRACK_SHORT.get(str(r.get("primary_track", "")), "")
    return f"{n_conf}/{int(n_pred)} ({ts})"


plot_df = out.copy()
plot_df["label"] = plot_df.apply(chart_label_either, axis=1)
plot_df["frac_plot"] = plot_df["primary_frac_confirmed_either"].fillna(-0.02)

source_colors = {
    "GENIE3 CD4/GENIE3 CD8": "#2166ac",
    "GENIE3 CD4": "#4393c3",
    "GENIE3 CD8": "#92c5de",
    "GREmLN": "#d6604d",
}
plot_df = plot_df.sort_values("frac_plot", ascending=True)
colors = [source_colors.get(s, "#888888") for s in plot_df["model_source"]]

fig, ax = plt.subplots(figsize=(11, max(8, len(plot_df) * 0.28)))
y = np.arange(len(plot_df))
ax.barh(y, plot_df["frac_plot"], color=colors, edgecolor="none", height=0.7)
ax.set_yticks(y)
ytl = []
for _, r in plot_df.iterrows():
    star = "*" if (r.get("crispri_context_matched") is False or r.get("crispri_context_matched") == 0) else ""
    ytl.append(f"{star} {r['TF']}".strip() if star else r["TF"])
ax.set_yticklabels(ytl)
ax.set_xlabel("Primary-track BTLA-DEG target confirmation fraction (either timeframe)")
ax.set_title(
    "NB-05 — CD4 CRISPRi target confirmation (36 strong TFs)\\n"
    + DE_CRITERION_EITHER,
    fontsize=11,
)
ax.axvline(0, color="0.5", linewidth=0.8)
for i, (_, r) in enumerate(plot_df.iterrows()):
    x = max(r["frac_plot"] + 0.01, 0.01) if r["frac_plot"] >= 0 else 0.01
    ax.text(min(x, 0.92), i, r["label"], va="center", fontsize=6.5)

patches = [mpatches.Patch(color=c, label=k) for k, c in source_colors.items()]
patches.append(mpatches.Patch(facecolor="none", edgecolor="none", label="* = CD8-primary (cross-context)"))
ax.legend(handles=patches, loc="lower right", fontsize=7, title="model_source")
fig.tight_layout()
fig.savefig(OUT_PNG_EITHER, dpi=150)
plt.show()
print(f"Wrote {OUT_PNG_EITHER.relative_to(ROOT)}")
""",
        "nb05-chart-either",
    ),
    md(
        """## Interpretation notes

- **Primary track** aligns predicted targets with the pipeline that put each TF on the 36 list; headline fraction is `primary_n_confirmed / primary_n_predicted`.
- **Only NFIL3** lacks a Stim8hr CRISPRi arm among the 36 TFs.
- **CD8-primary TFs** (marked *) use CD8 GENIE3 targets but CD4 perturb knockdown — cross-context; interpret cautiously.
- **Confirmation** = `adj_p_value < 0.05` in the TF's Stim8hr arm (no signed direction requirement). Low global confirmation rate is common; hypergeom tests enrichment vs all arm DE genes.
- **Supplementary dual-timepoint columns** (`*_8hr`, `*_48hr`, `*_either`): a target counts as confirmed in `either` if DE in Stim8hr **or** Stim48hr. Stim8hr remains the headline CSV metric (matches CD4 GRN inference context). Chart: `nb05_crispri_confirmation_chart_either.png` plots the either-timeframe fraction.
- **Legacy columns** (`genie3_cd4_*`, `gremln_*`) remain in the CSV for cross-track comparison.
""",
        "nb05-interpret",
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1))
print(f"Wrote {OUT}")
