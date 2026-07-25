#!/usr/bin/env python3
"""Generate BTLA CSLS Multi-Omics notebooks 08a–08e (inline analysis code)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks/BTLA_CSLS_MultiOmics"


def md(src: str, cell_id: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str, cell_id: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def write_nb(name: str, cells: list) -> None:
    path = NB_DIR / name
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": cells,
    }
    path.write_text(json.dumps(nb, indent=1))
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------
# 08a
# ---------------------------------------------------------------------------
NB08A = [
    md(
        """# 08a — BTLA 4 h DEG registry

Extract, filter, and audit 4 h differential-expression panels for three contrasts:

- **BTLA_TCR_vs_TCR** — incremental BTLA effect on a TCR background
- **BTLA_TCR_vs_UC** — net state after TCR+BTLA versus unstimulated control
- **TCR_vs_UC** — TCR activation programme

**Thresholds:** adjusted P < 0.05 and |log2FC| ≥ log2(1.5).

**Outputs:** `results/btla_csls_multiomics/`
""",
        "08a-title",
    ),
    code(
        """from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

PADJ_MAX = 0.05
LFC_MIN = np.log2(1.5)  # 0.585


def find_repo_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "results").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root")


ROOT = find_repo_root(Path.cwd())
RESULTS = ROOT / "results" / "btla_csls_multiomics"
RESULTS.mkdir(parents=True, exist_ok=True)
DEG_DIR = ROOT / "data" / "btla_deg"
DEG_DIR.mkdir(parents=True, exist_ok=True)

CONTRASTS = {
    "BTLA_TCR_vs_TCR": {
        "suffix": "BTLAvsTCR",
        "numerator": "TCR+BTLA",
        "denominator": "TCR",
        "paths": [
            DEG_DIR / "BTLAvsTCR_4h_DEGs.csv",
            DEG_DIR / "BTLAvsTCR_4h_DEGs - BTLAvsTCR_4h_DEGs.csv",
        ],
    },
    "BTLA_TCR_vs_UC": {
        "suffix": "BTLA_vsUC",
        "numerator": "TCR+BTLA",
        "denominator": "UC",
        "paths": [DEG_DIR / "BTLA_vsUC_4h_DEGs.csv"],
    },
    "TCR_vs_UC": {
        "suffix": "TCRvsUC",
        "numerator": "TCR",
        "denominator": "UC",
        "paths": [
            DEG_DIR / "TCRvsUC_4h_DEGs.csv",
            ROOT.parent / "data" / "original_processed_data" / "TCRvsUC_4h_DEGs.csv",
        ],
    },
}

print(f"ROOT={ROOT}")
print(f"RESULTS={RESULTS}")
""",
        "08a-setup",
    ),
    code(
        """def resolve_deg_path(paths: list) -> Path:
    for p in paths:
        if Path(p).exists():
            return Path(p)
    raise FileNotFoundError(f"No DEG file found among: {paths}")


def load_raw_deg(contrast_id: str, spec: dict) -> pd.DataFrame:
    path = resolve_deg_path(spec["paths"])
    df = pd.read_csv(path)
    if contrast_id == "TCR_vs_UC":
        dest = DEG_DIR / "TCRvsUC_4h_DEGs.csv"
        if path.resolve() != dest.resolve() and not dest.exists():
            shutil.copy2(path, dest)
            print(f"Copied TCR_vs_UC DEGs to {dest}")
    return df.assign(source_file=str(path))


def filter_degs(df: pd.DataFrame) -> pd.DataFrame:
    out = df.loc[
        (df["padj"] < PADJ_MAX) & (df["log2FoldChange"].abs() >= LFC_MIN)
    ].copy()
    out["direction"] = np.where(out["log2FoldChange"] > 0, "up", "down")
    out["is_significant"] = True
    return out


raw_tables = {}
filtered_tables = {}
for cid, spec in CONTRASTS.items():
    raw = load_raw_deg(cid, spec)
    filt = filter_degs(raw)
    raw_tables[cid] = raw
    filtered_tables[cid] = filt
    print(f"{cid}: raw={len(raw)} filtered={len(filt)} up={(filt.direction=='up').sum()} down={(filt.direction=='down').sum()}")
""",
        "08a-load",
    ),
    code(
        """gene_rows = []
for contrast_id, df in filtered_tables.items():
    for _, row in df.iterrows():
        gene_rows.append({
            "gene": row["gene"],
            "contrast_id": contrast_id,
            "log2FoldChange": row["log2FoldChange"],
            "padj": row["padj"],
            "direction": row["direction"],
            "source_file": row["source_file"],
            "is_significant": True,
        })

gene_level = pd.DataFrame(gene_rows)
display(gene_level.head(10))
""",
        "08a-gene-level",
    ),
    code(
        """btla = filtered_tables["BTLA_TCR_vs_TCR"]
tcr = filtered_tables["TCR_vs_UC"]

merged = btla[["gene", "log2FoldChange", "padj", "direction"]].merge(
    tcr[["gene", "log2FoldChange", "padj", "direction"]],
    on="gene",
    suffixes=("_btla", "_tcr"),
)

antagonistic = merged[
    np.sign(merged["log2FoldChange_btla"]) != np.sign(merged["log2FoldChange_tcr"])
]
tcr_up_btla_down = merged[
    (merged["log2FoldChange_tcr"] > 0) & (merged["log2FoldChange_btla"] < 0)
]
tcr_down_btla_up = merged[
    (merged["log2FoldChange_tcr"] < 0) & (merged["log2FoldChange_btla"] > 0)
]
btla_only = set(btla["gene"]) - set(tcr["gene"])

EXPECTED = {
    "BTLA_TCR_vs_TCR_full": 249,
    "BTLA_TCR_vs_TCR_up": 103,
    "BTLA_TCR_vs_TCR_down": 146,
    "TCR_vs_UC_full": 579,
    "antagonistic_core": 130,
    "TCR_up_BTLA_down": 109,
    "TCR_down_BTLA_up": 21,
    "BTLA_only_nonoverlap": 119,
}

OBSERVED = {
    "BTLA_TCR_vs_TCR_full": len(btla),
    "BTLA_TCR_vs_TCR_up": (btla["direction"] == "up").sum(),
    "BTLA_TCR_vs_TCR_down": (btla["direction"] == "down").sum(),
    "TCR_vs_UC_full": len(tcr),
    "antagonistic_core": len(antagonistic),
    "TCR_up_BTLA_down": len(tcr_up_btla_down),
    "TCR_down_BTLA_up": len(tcr_down_btla_up),
    "BTLA_only_nonoverlap": len(btla_only),
}

audit = pd.DataFrame([
    {"metric": k, "expected": EXPECTED[k], "observed": OBSERVED[k], "pass": OBSERVED[k] == EXPECTED[k]}
    for k in EXPECTED
])
display(audit)

failed = audit.loc[~audit["pass"]]
if not failed.empty:
    print("ASSERTION FAILURE — discrepant metrics:")
    display(failed)
    raise SystemExit("Hard assertions failed; inspect discrepant genes above.")

print("All hard assertions passed.")
""",
        "08a-assert",
    ),
    code(
        """registry_rows = []
for contrast_id, spec in CONTRASTS.items():
    df = filtered_tables[contrast_id]
    registry_rows.append({
        "contrast_id": contrast_id,
        "file_suffix": spec["suffix"],
        "numerator": spec["numerator"],
        "denominator": spec["denominator"],
        "timepoint": "4h",
        "padj_max": PADJ_MAX,
        "lfc_min": LFC_MIN,
        "n_degs": len(df),
        "n_up": (df["direction"] == "up").sum(),
        "n_down": (df["direction"] == "down").sum(),
    })

contrast_registry = pd.DataFrame(registry_rows)
contrast_registry.to_csv(RESULTS / "btla_4h_deg_contrast_registry.csv", index=False)
gene_level.to_csv(RESULTS / "btla_4h_deg_gene_level_table.csv", index=False)

display(contrast_registry)
""",
        "08a-registry",
    ),
    code(
        """# Up/down counts by contrast
count_table = contrast_registry[["contrast_id", "n_up", "n_down", "n_degs"]].copy()
display(count_table)

# Overlap matrix between the three contrasts
contrast_ids = list(CONTRASTS.keys())
sets = {cid: set(filtered_tables[cid]["gene"]) for cid in contrast_ids}
overlap = pd.DataFrame(index=contrast_ids, columns=contrast_ids, dtype=int)
for a in contrast_ids:
    for b in contrast_ids:
        overlap.loc[a, b] = len(sets[a] & sets[b])
display(overlap)

# Sign-quadrant table (inner join of significant genes)
quadrant = pd.DataFrame({
    "quadrant": [
        "TCR_up_BTLA_down",
        "TCR_down_BTLA_up",
        "same_sign_both",
        "antagonistic_total",
    ],
    "n_genes": [
        len(tcr_up_btla_down),
        len(tcr_down_btla_up),
        len(merged) - len(antagonistic),
        len(antagonistic),
    ],
})
display(quadrant)
""",
        "08a-summary",
    ),
    code(
        """fig, ax = plt.subplots(figsize=(8, 7))
x = merged["log2FoldChange_tcr"]
y = merged["log2FoldChange_btla"]
ax.scatter(x, y, s=12, alpha=0.35, c="grey", label="shared significant")

mask_tud = (merged["log2FoldChange_tcr"] > 0) & (merged["log2FoldChange_btla"] < 0)
mask_tdbu = (merged["log2FoldChange_tcr"] < 0) & (merged["log2FoldChange_btla"] > 0)
ax.scatter(merged.loc[mask_tud, "log2FoldChange_tcr"], merged.loc[mask_tud, "log2FoldChange_btla"],
           s=18, alpha=0.7, c="tab:red", label="TCR-up / BTLA-down")
ax.scatter(merged.loc[mask_tdbu, "log2FoldChange_tcr"], merged.loc[mask_tdbu, "log2FoldChange_btla"],
           s=18, alpha=0.7, c="tab:blue", label="TCR-down / BTLA-up")

ax.axhline(0, color="k", lw=0.5)
ax.axvline(0, color="k", lw=0.5)
ax.set_xlabel("log2FC TCR_vs_UC (TCR activation)")
ax.set_ylabel("log2FC BTLA_TCR_vs_TCR (incremental BTLA)")
ax.set_title("4 h sign quadrants: BTLA incremental vs TCR activation")
ax.legend(loc="best", fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "btla_4h_deg_sign_quadrant_scatter.png", dpi=150)
plt.show()
""",
        "08a-plot",
    ),
]

# ---------------------------------------------------------------------------
# 08b
# ---------------------------------------------------------------------------
NB08B = [
    md(
        """# 08b — BTLA vs TCR TF rankings (GREmLN CSLS + GENIE3)

Generate TF ranking tables for the primary **4 h BTLA_TCR_vs_TCR** panel.

- **GREmLN:** CSLS only (k=10, top-100 neighbours). Seed genes **included** and flagged.
- **GENIE3:** directed TF→target connectivity; rank on incoming weight sum; hybrid score supplementary.

Seed transcription factors are **response genes** in the DEG panel — not standalone model discoveries.

**No held-out recovery, no cosine, no model-winner claims.**
""",
        "08b-title",
    ),
    code(
        """from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats import hypergeom, rankdata
from statsmodels.stats.multitest import multipletests


def find_repo_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "results").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root")


ROOT = find_repo_root(Path.cwd())
RESULTS = ROOT / "results" / "btla_csls_multiomics"
GREMLN_H5AD = ROOT / "runs/gremln_cd4_broad/2026-06-11_cd4_broad_750k_v01/gremln_gene_emb.h5ad"
GENIE3_EDGES = ROOT / "runs/genie3_cd4/2026-05-28_cd4_perturb_4khvg_v01/grn_edges.tsv"
TF_LIST = ROOT / "resources/tf_lists/human_tfs_pySCENIC.txt"
CSLS_K = 10
TOPN_NEIGHBOURS = 100

deg_table = pd.read_csv(RESULTS / "btla_4h_deg_gene_level_table.csv")
seeds_df = deg_table[deg_table["contrast_id"] == "BTLA_TCR_vs_TCR"].copy()
seed_genes = set(seeds_df["gene"])
seed_direction = dict(zip(seeds_df["gene"], seeds_df["direction"]))

tfs = {
    line.strip()
    for line in TF_LIST.read_text().splitlines()
    if line.strip() and not line.startswith("#")
}

print(f"Seeds: {len(seed_genes)} | TF list: {len(tfs)}")
""",
        "08b-setup",
    ),
    code(
        """def load_gremln_embeddings(path: Path):
    g = ad.read_h5ad(path)
    X = np.asarray(g.X, dtype=np.float64)
    hugo = g.obs["hugo"].astype(str).values
    seen, genes, rows = set(), [], []
    for i, sym in enumerate(hugo):
        if sym not in seen:
            seen.add(sym)
            genes.append(sym)
            rows.append(i)
    return genes, X[rows]


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    Xn = X / norms
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    return S


def compute_csls_matrix(S: np.ndarray, k: int = 10) -> np.ndarray:
    Sf = np.where(np.isfinite(S), S, -np.inf)
    rk = np.sort(Sf, axis=1)[:, -k:].mean(axis=1)
    return 2 * S - rk[:, None] - rk[None, :]


def score_genes_by_seed_neighbours(genes, S, seed_genes, topn=100, exclude_seeds=False):
    seed_in = {g for g in seed_genes if g in set(genes)}
    G = len(genes)
    is_seed = np.array([g in seed_in for g in genes])
    K = int(is_seed.sum())
    base_rate = K / G if G else 0.0
    dcount = np.empty(G, dtype=int)
    pval = np.ones(G)
    for i in range(G):
        nn = np.argpartition(-S[i], min(topn, G - 1))[:topn]
        x = int(is_seed[nn].sum())
        dcount[i] = x
        M = G - 1
        nsucc = K - int(is_seed[i])
        pval[i] = hypergeom.sf(x - 1, M, nsucc, topn) if nsucc >= 0 else 1.0
    fold = (dcount / topn) / base_rate if base_rate > 0 else np.zeros(G)
    out = pd.DataFrame({
        "gene": genes,
        "gremln_csls_score": dcount,
        "fold_enrichment": fold,
        "hypergeom_p": pval,
        "is_seed": is_seed,
    })
    if exclude_seeds:
        out = out.loc[~out["is_seed"]].copy()
    return out.sort_values("gremln_csls_score", ascending=False).reset_index(drop=True)


genes, X = load_gremln_embeddings(GREMLN_H5AD)
S_raw = cosine_similarity_matrix(X)
S_csls = compute_csls_matrix(S_raw, k=CSLS_K)
gene_universe = set(genes)

ranked_genes = score_genes_by_seed_neighbours(
    genes, S_csls, seed_genes, topn=TOPN_NEIGHBOURS, exclude_seeds=False
)
gremln_tf = ranked_genes[ranked_genes["gene"].isin(tfs)].copy()
gremln_tf["gremln_csls_rank"] = rankdata(-gremln_tf["gremln_csls_score"], method="dense").astype(int)
if not gremln_tf.empty:
    gremln_tf["fdr_bh"] = multipletests(gremln_tf["hypergeom_p"].values, method="fdr_bh")[1]

gremln_tf["is_tf"] = True
gremln_tf["is_BTLA_vs_TCR_seed"] = gremln_tf["gene"].isin(seed_genes)
gremln_tf["BTLA_vs_TCR_direction"] = gremln_tf["gene"].map(
    lambda g: f"BTLA_{seed_direction[g]}" if g in seed_direction else "not_seed"
)

display(gremln_tf.head(15))
""",
        "08b-csls",
    ),
    code(
        '''"""GENIE3 scoring against BTLA_TCR_vs_TCR seed panel.

Primary (incoming):
    genie3_score_incoming(g) = sum(weight) for edges regulator=g -> target in seeds

Supplementary (hybrid, NB-07 reference):
    genie3_score_hybrid(g) = genie3_score_incoming(g)
                           + 0.5 * sum(weight) for edges g -> target where g is a seed TF
"""

edges = pd.read_csv(GENIE3_EDGES, sep="\\t")
edges["regulator"] = edges["regulator"].astype(str)
edges["target"] = edges["target"].astype(str)
edges = edges[edges["regulator"].isin(gene_universe) & edges["target"].isin(gene_universe)]

seed_targets = edges[edges["target"].isin(seed_genes)]
incoming = (
    seed_targets.groupby("regulator")["weight"]
    .agg(n_seed_targets="count", genie3_score_incoming="sum")
    .reset_index()
    .rename(columns={"regulator": "gene"})
)
incoming = incoming[incoming["gene"].isin(tfs)]

seed_tfs = seed_genes & tfs
out_edges = edges[edges["regulator"].isin(seed_tfs)]
outgoing = (
    out_edges.groupby("regulator")["weight"]
    .agg(out_n="count", out_sum="sum")
    .reset_index()
    .rename(columns={"regulator": "gene"})
)

genie3_tf = incoming.merge(outgoing, on="gene", how="outer").fillna(0)
genie3_tf["genie3_score_hybrid"] = genie3_tf["genie3_score_incoming"] + 0.5 * genie3_tf["out_sum"]
genie3_tf = genie3_tf.sort_values("genie3_score_incoming", ascending=False).reset_index(drop=True)
genie3_tf["genie3_score"] = genie3_tf["genie3_score_incoming"]
genie3_tf["genie3_rank"] = rankdata(-genie3_tf["genie3_score"], method="dense").astype(int)
genie3_tf["genie3_rank_hybrid"] = rankdata(-genie3_tf["genie3_score_hybrid"], method="dense").astype(int)
genie3_tf["is_tf"] = True
genie3_tf["is_BTLA_vs_TCR_seed"] = genie3_tf["gene"].isin(seed_genes)
genie3_tf["BTLA_vs_TCR_direction"] = genie3_tf["gene"].map(
    lambda g: f"BTLA_{seed_direction[g]}" if g in seed_direction else "not_seed"
)

display(genie3_tf.head(15))
''',
        "08b-genie3",
    ),
    md(
        """## Supplementary — GENIE3 on the full graph (no GREmLN universe filter)

The primary table above restricts GENIE3 edges to the ~1,599 GREmLN gene panel (78/249 seed DEGs reachable as targets).

Below we repeat **incoming-only** scoring on the **full** `grn_edges.tsv` (all targets in the kept 50k-edge graph; 106/249 seeds reachable). This is **not** used for the main rank matrix — it shows how much rankings shift when seed coverage increases.""",
        "08b-genie3-full-md",
    ),
    code(
        '''def score_genie3_incoming(edges_df: pd.DataFrame, label: str) -> pd.DataFrame:
    seed_edges = edges_df[edges_df["target"].isin(seed_genes)]
    inc = (
        seed_edges.groupby("regulator")["weight"]
        .agg(n_seed_targets="count", genie3_score_incoming="sum")
        .reset_index()
        .rename(columns={"regulator": "gene"})
    )
    inc = inc[inc["gene"].isin(tfs)].sort_values("genie3_score_incoming", ascending=False)
    inc["genie3_rank"] = rankdata(-inc["genie3_score_incoming"], method="dense").astype(int)
    inc["panel"] = label
    return inc

edges_full = pd.read_csv(GENIE3_EDGES, sep="\\t")
edges_full["regulator"] = edges_full["regulator"].astype(str)
edges_full["target"] = edges_full["target"].astype(str)
edges_restricted = edges_full[edges_full["regulator"].isin(gene_universe) & edges_full["target"].isin(gene_universe)]

genie3_full = score_genie3_incoming(edges_full, "full_genie3_graph")
genie3_restricted = score_genie3_incoming(edges_restricted, "gremln_universe")

n_seeds_full = edges_full.loc[edges_full["target"].isin(seed_genes), "target"].nunique()
n_seeds_restricted = edges_restricted.loc[edges_restricted["target"].isin(seed_genes), "target"].nunique()
print(f"Seed targets reachable — full: {n_seeds_full}, GREmLN panel: {n_seeds_restricted}")

cmp = genie3_full[["gene","genie3_rank","genie3_score_incoming","n_seed_targets"]].merge(
    genie3_restricted[["gene","genie3_rank","genie3_score_incoming","n_seed_targets"]],
    on="gene", suffixes=("_full","_restricted"), how="outer")
cmp["rank_change"] = cmp["genie3_rank_restricted"] - cmp["genie3_rank_full"]

for k in (25, 50):
    f, r = set(genie3_full.head(k)["gene"]), set(genie3_restricted.head(k)["gene"])
    print(f"Top-{k} overlap: {len(f & r)}/{k} | only full: {sorted(f-r)} | only restricted: {sorted(r-f)}")

display(genie3_full.head(25))
display(cmp.dropna().sort_values("rank_change", ascending=False).head(15))
genie3_full.to_csv(RESULTS / "btla_vs_tcr_genie3_tf_ranking_full_universe.csv", index=False)
cmp.to_csv(RESULTS / "btla_vs_tcr_genie3_full_vs_restricted.csv", index=False)
''',
        "08b-genie3-full",
    ),
    code(
        """gremln_out = gremln_tf[[
    "gene", "is_tf", "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
    "gremln_csls_score", "gremln_csls_rank", "fold_enrichment", "hypergeom_p", "fdr_bh",
]].copy()
genie3_out = genie3_tf[[
    "gene", "is_tf", "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
    "genie3_score", "genie3_rank", "genie3_score_hybrid", "genie3_rank_hybrid",
    "n_seed_targets",
]].copy()

rank_matrix = pd.merge(
    gremln_out, genie3_out, on=["gene", "is_tf", "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction"],
    how="outer",
)
rank_matrix["present_in_gremln"] = rank_matrix["gremln_csls_rank"].notna()
rank_matrix["present_in_genie3"] = rank_matrix["genie3_rank"].notna()
rank_matrix["rank_difference"] = rank_matrix["gremln_csls_rank"] - rank_matrix["genie3_rank"]
rank_matrix["seed_label"] = np.where(rank_matrix["is_BTLA_vs_TCR_seed"], "★ seed", "")

gremln_out.to_csv(RESULTS / "btla_vs_tcr_gremln_csls_tf_ranking.csv", index=False)
genie3_out.to_csv(RESULTS / "btla_vs_tcr_genie3_tf_ranking.csv", index=False)
rank_matrix.to_csv(RESULTS / "btla_vs_tcr_tf_rank_matrix.csv", index=False)

print("Saved ranking CSVs.")
""",
        "08b-save",
    ),
    code(
        """def show_top(df, rank_col, n=50, label=""):
  sub = df.nsmallest(n, rank_col)[
      ["gene", rank_col, "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction", "seed_label"]
      if "seed_label" in df.columns else
      ["gene", rank_col, "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction"]
  ].copy()
  print(f"\\n=== Top {n} {label} ===")
  display(sub)

rm = rank_matrix.copy()
show_top(rm.dropna(subset=["gremln_csls_rank"]), "gremln_csls_rank", 50, "GREmLN CSLS")
show_top(rm.dropna(subset=["genie3_rank"]), "genie3_rank", 50, "GENIE3 (incoming)")

for k in [25, 50]:
    g_set = set(rm.nsmallest(k, "gremln_csls_rank")["gene"])
    j_set = set(rm.nsmallest(k, "genie3_rank")["gene"])
    print(f"Top-{k} overlap: {len(g_set & j_set)} genes — {sorted(g_set & j_set)}")

seed_in_top = rm.nsmallest(50, "gremln_csls_rank").loc[rm.nsmallest(50, "gremln_csls_rank")["is_BTLA_vs_TCR_seed"]]
print(f"\\nSeed TFs in GREmLN top 50: {seed_in_top['gene'].tolist()}")
seed_in_top_g3 = rm.nsmallest(50, "genie3_rank").loc[rm.nsmallest(50, "genie3_rank")["is_BTLA_vs_TCR_seed"]]
print(f"Seed TFs in GENIE3 top 50: {seed_in_top_g3['gene'].tolist()}")
""",
        "08b-display",
    ),
]

# ---------------------------------------------------------------------------
# 08c
# ---------------------------------------------------------------------------
NB08C = [
    md(
        """# 08c — BTLA TF candidate union

Define a deduplicated transcription-factor review set from GREmLN CSLS and GENIE3 rankings.

**Primary shortlist:** top 25 GREmLN CSLS + top 25 GENIE3 incoming (44 unique TFs).

**Extended union:** adds shared top-50, observed seed/response TFs, and canonical controls for downstream review.

**No biological interpretation in this notebook** — only candidate selection and annotation.
""",
        "08c-title",
    ),
    code(
        """from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display


def find_repo_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "results").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root")


ROOT = find_repo_root(Path.cwd())
RESULTS = ROOT / "results" / "btla_csls_multiomics"

rank_matrix = pd.read_csv(RESULTS / "btla_vs_tcr_tf_rank_matrix.csv")
deg_table = pd.read_csv(RESULTS / "btla_4h_deg_gene_level_table.csv")

OBSERVED_SEED_TFS = [
    "REL", "BACH2", "TBX21", "NR4A3", "POU2AF1", "EGR2", "BHLHE40",
    "JUNB", "IRF8", "NFATC1", "NFKB1", "RELA", "JUN", "FOS",
]
CANONICAL_CONTROLS = [
    "PTPN11", "PTPN6", "CD3E", "LAT", "LCP2", "PRKCQ",
    "NFATC1", "NFKB1", "RELA", "JUN", "FOS",
]

rm = rank_matrix.copy()
rm_valid_g = rm.dropna(subset=["gremln_csls_rank"])
rm_valid_j = rm.dropna(subset=["genie3_rank"])

gremln_top25 = set(rm_valid_g.nsmallest(25, "gremln_csls_rank")["gene"])
genie3_top25 = set(rm_valid_j.nsmallest(25, "genie3_rank")["gene"])
gremln_top50 = set(rm_valid_g.nsmallest(50, "gremln_csls_rank")["gene"])
genie3_top50 = set(rm_valid_j.nsmallest(50, "genie3_rank")["gene"])
shared_top50 = gremln_top50 & genie3_top50
top25_union = gremln_top25 | genie3_top25
top25_overlap = gremln_top25 & genie3_top25

print(f"GREmLN top 25: {len(gremln_top25)} | GENIE3 top 25: {len(genie3_top25)}")
print(f"Union: {len(top25_union)} | Overlap: {len(top25_overlap)} — {sorted(top25_overlap)}")
""",
        "08c-setup",
    ),
    code(
        """# --- Top 25 tables from each method ---

gremln_top25_table = (
    rm_valid_g.nsmallest(25, "gremln_csls_rank")[
        [
            "gene", "gremln_csls_rank", "gremln_csls_score", "fold_enrichment",
            "hypergeom_p", "fdr_bh", "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
        ]
    ]
    .assign(in_GENIE3_top25=lambda d: d["gene"].isin(genie3_top25))
    .reset_index(drop=True)
)

genie3_top25_table = (
    rm_valid_j.nsmallest(25, "genie3_rank")[
        [
            "gene", "genie3_rank", "genie3_score", "genie3_score_hybrid",
            "genie3_rank_hybrid", "n_seed_targets",
            "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
        ]
    ]
    .assign(in_GREmLN_top25=lambda d: d["gene"].isin(gremln_top25))
    .reset_index(drop=True)
)

top25_union_table = (
    rm[rm["gene"].isin(top25_union)]
    .copy()
    .assign(
        in_GREmLN_top25=lambda d: d["gene"].isin(gremln_top25),
        in_GENIE3_top25=lambda d: d["gene"].isin(genie3_top25),
        in_both_top25=lambda d: d["gene"].isin(top25_overlap),
        source=lambda d: np.where(
            d["in_both_top25"], "both",
            np.where(d["in_GREmLN_top25"], "GREmLN_only", "GENIE3_only"),
        ),
    )
    .sort_values(["gremln_csls_rank", "genie3_rank"], na_position="last")
    [[
        "gene", "source", "in_GREmLN_top25", "in_GENIE3_top25", "in_both_top25",
        "gremln_csls_rank", "gremln_csls_score", "genie3_rank", "genie3_score",
        "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
    ]]
    .reset_index(drop=True)
)

print("=== GREmLN CSLS — top 25 ===")
display(gremln_top25_table)
print("=== GENIE3 incoming — top 25 ===")
display(genie3_top25_table)
print(f"=== Union of top 25 + top 25 (n={len(top25_union_table)}) ===")
display(top25_union_table)

gremln_top25_table.to_csv(RESULTS / "btla_tf_gremln_top25.csv", index=False)
genie3_top25_table.to_csv(RESULTS / "btla_tf_genie3_top25.csv", index=False)
top25_union_table.to_csv(RESULTS / "btla_tf_top25_union.csv", index=False)
print("Saved: btla_tf_gremln_top25.csv, btla_tf_genie3_top25.csv, btla_tf_top25_union.csv")
""",
        "08c-top25",
    ),
    code(
        """all_genes = sorted(
    top25_union | shared_top50
    | set(OBSERVED_SEED_TFS) | set(CANONICAL_CONTROLS)
)

def categories_for(gene: str) -> list:
    cats = []
    if gene in gremln_top25:
        cats.append("GREmLN_top25")
    if gene in genie3_top25:
        cats.append("GENIE3_top25")
    if gene in shared_top50:
        cats.append("shared_top50")
    if gene in OBSERVED_SEED_TFS:
        cats.append("observed_seed_TF")
    if gene in CANONICAL_CONTROLS:
        cats.append("canonical_control")
    return cats

def included_because_text(cats: list) -> str:
    parts = []
    if "GREmLN_top25" in cats:
        parts.append("top-25 GREmLN CSLS")
    if "GENIE3_top25" in cats:
        parts.append("top-25 GENIE3 incoming")
    if "shared_top50" in cats:
        parts.append("in both top-50 lists")
    if "observed_seed_TF" in cats:
        parts.append("observed seed/response TF of interest")
    if "canonical_control" in cats:
        parts.append("canonical BTLA/TCR control")
    return "; ".join(parts) if parts else "manual inclusion"

# Cross-contrast DEG annotations
def contrast_map(contrast_id: str) -> dict:
    sub = deg_table[deg_table["contrast_id"] == contrast_id]
    return dict(zip(sub["gene"], sub["direction"]))

btla_uc = contrast_map("BTLA_TCR_vs_UC")
tcr_uc = contrast_map("TCR_vs_UC")
btla_tcr = contrast_map("BTLA_TCR_vs_TCR")

rows = []
for gene in all_genes:
    cats = categories_for(gene)
    row_rm = rm[rm["gene"] == gene]
    rows.append({
        "gene": gene,
        "is_tf": bool(row_rm["is_tf"].iloc[0]) if len(row_rm) else gene in OBSERVED_SEED_TFS,
        "candidate_categories": ";".join(cats),
        "included_because": included_because_text(cats),
        "is_BTLA_vs_TCR_seed": gene in btla_tcr,
        "BTLA_vs_TCR_direction": (
            f"BTLA_{btla_tcr[gene]}" if gene in btla_tcr else "not_seed"
        ),
        "is_BTLA_vs_UC_DEG": gene in btla_uc,
        "BTLA_vs_UC_direction": btla_uc.get(gene, "not_DEG"),
        "is_TCR_vs_UC_DEG": gene in tcr_uc,
        "TCR_vs_UC_direction": tcr_uc.get(gene, "not_DEG"),
        "gremln_csls_rank": row_rm["gremln_csls_rank"].iloc[0] if len(row_rm) else np.nan,
        "gremln_csls_score": row_rm["gremln_csls_score"].iloc[0] if len(row_rm) else np.nan,
        "genie3_rank": row_rm["genie3_rank"].iloc[0] if len(row_rm) else np.nan,
        "genie3_score": row_rm["genie3_score"].iloc[0] if len(row_rm) else np.nan,
        "shared_by_GREmLN_and_GENIE3": gene in shared_top50,
        "notes": "categories are non-exclusive",
    })

candidate_union = pd.DataFrame(rows)
candidate_union["min_rank"] = candidate_union[["gremln_csls_rank", "genie3_rank"]].min(axis=1)
candidate_union = candidate_union.sort_values("min_rank", na_position="last")

candidate_union.to_csv(RESULTS / "btla_tf_candidate_union.csv", index=False)
print(f"\\nFull candidate union (extended rules): {len(candidate_union)} genes")
display(candidate_union)
""",
        "08c-main",
    ),
]

# ---------------------------------------------------------------------------
# 08d
# ---------------------------------------------------------------------------
NB08D = [
    md(
        """# 08d — BTLA TF Paperclip literature review (GREmLN vs GENIE3 top-25)

Separate Paperclip evidence tables for the **GREmLN CSLS top-25** and **GENIE3 incoming top-25** from 08c.

Format mirrors NB-04 (`04_paperclip_tf_evidence_review.ipynb`): primary phenotype **`TCR inhibition`** plus 12 related terms (13 queries per TF), colour-coded results matrix, rows sorted by model ranking metric.

**Paperclip is a literature/evidence-review tool, not a predictive model.** It is not included in model-ranking metrics.
""",
        "08d-title",
    ),
    md(
        """## Live Paperclip searches (run once from repo root)

```bash
python scripts/run_nb08d_paperclip.py          # seed from NB-04 + search missing TFs
python scripts/grade_nb08d_cards.py            # import NB-04 grades + curated table
```

Cards and raw logs: `data/paperclip/nb08d/`. Re-runs are idempotent unless `--force`.
""",
        "08d-paperclip-run",
    ),
    code(
        """import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display


def find_repo_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "results").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root")


ROOT = find_repo_root(Path.cwd())
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from run_nb04_paperclip import parse_paperclip_output

RESULTS = ROOT / "results" / "btla_csls_multiomics"
PAPERCLIP_DIR = ROOT / "data" / "paperclip" / "nb08d"
RAW_DIR = PAPERCLIP_DIR / "raw"
CARDS_DIR = PAPERCLIP_DIR / "evidence_cards"

PAPERCLIP_PRIMARY_PHENOTYPE = "TCR inhibition"
PAPERCLIP_N_SEARCH_TERMS = 13

JUDGE_COLORS = {
    "strong": "#2d6a4f",
    "moderate": "#95d5b2",
    "weak": "#ffd166",
    "no direct evidence found": "#e9ecef",
    "pending_review": "#dee2e6",
}
JUDGE_ORDER = ["strong", "moderate", "weak", "no direct evidence found", "pending_review"]

STRENGTH_MAP = {
    "strong": "strong_indirect",
    "moderate": "moderate_indirect",
    "weak": "weak_contextual",
    "no direct evidence found": "none_found",
    "pending_review": "not_reviewed",
}


def _load_card(tf: str) -> dict:
    p = CARDS_DIR / f"{tf}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _papers_str(card: dict) -> str:
    bits = []
    for p in card.get("top_papers") or []:
        t = p.get("title", "")
        ids = []
        if p.get("PMID"):
            ids.append(f"PMID:{p['PMID']}")
        if p.get("DOI"):
            ids.append(f"DOI:{p['DOI']}")
        bits.append(" ".join([t] + ids))
    return " | ".join(bits)


def _paperclip_paper_counts(tf: str, card=None) -> dict:
    # Unique papers across queries (raw log); fallback to graded card top_papers.
    path = RAW_DIR / f"{tf}.txt"
    n_queries = 0
    seen = set()
    if path.exists():
        text = path.read_text()
        for chunk in text.split("-- QUERY:")[1:]:
            n_queries += 1
            body = chunk.split("\\n", 1)[1] if "\\n" in chunk else chunk
            for rec in parse_paperclip_output(body):
                key = rec.get("doi") or rec.get("id") or rec.get("title")
                if key:
                    seen.add(key)
    if not seen and card:
        for p in card.get("top_papers") or []:
            key = p.get("DOI") or p.get("PMID") or p.get("id") or p.get("title")
            if key:
                seen.add(key)
    return {
        "paperclip_n_papers_found": len(seen),
        "paperclip_n_search_queries": n_queries,
    }


def build_panel_table(rank_df: pd.DataFrame, model_source: str, sort_col: str,
                      metric_label: str) -> pd.DataFrame:
    rows = []
    for _, r in rank_df.iterrows():
        tf = r["gene"]
        card = _load_card(tf)
        counts = _paperclip_paper_counts(tf, card)
        metric = float(r[sort_col])
        rows.append({
            "TF": tf,
            "model_source": model_source,
            "rank_metric": round(metric, 4),
            "rank_metric_label": metric_label,
            "gremln_csls_rank": r.get("gremln_csls_rank", np.nan),
            "genie3_rank": r.get("genie3_rank", np.nan),
            "is_BTLA_vs_TCR_seed": bool(r.get("is_BTLA_vs_TCR_seed", False)),
            "paperclip_primary_phenotype": card.get("phenotype_label", PAPERCLIP_PRIMARY_PHENOTYPE),
            "paperclip_n_search_terms": PAPERCLIP_N_SEARCH_TERMS,
            "paperclip_n_papers_found": counts["paperclip_n_papers_found"],
            "paperclip_n_search_queries": counts["paperclip_n_search_queries"],
            "paperclip_n_papers_in_card": len(card.get("top_papers") or []),
            "paperclip_summary_judgement": card.get("summary_judgement", "pending_review"),
            "paperclip_evidence_tier": card.get("evidence_tier", ""),
            "paperclip_direction": card.get("direction", "unclear"),
            "paperclip_confidence_score": card.get("confidence_score_1_to_5"),
            "paperclip_short_rationale": card.get("short_rationale", ""),
            "paperclip_top_papers": _papers_str(card),
            "paperclip_status": card.get("status", "missing"),
        })
    out = pd.DataFrame(rows).sort_values("rank_metric", ascending=False).reset_index(drop=True)
    return out


def plot_paperclip_matrix(plot_df: pd.DataFrame, title: str, png_path: Path,
                          metric_fmt: str) -> None:
    n = len(plot_df)
    fig_h = max(8, n * 0.28)
    fig, ax = plt.subplots(figsize=(14, fig_h))
    y_pos = np.arange(n)
    for i, (_, row) in enumerate(plot_df.iterrows()):
        j = row["paperclip_summary_judgement"]
        color = JUDGE_COLORS.get(j, "#cccccc")
        ax.barh(i, 1.0, color=color, edgecolor="white", linewidth=0.5)
        tier = (row["paperclip_evidence_tier"] or "")[:28]
        dirn = (row["paperclip_direction"] or "")[:32]
        src = (row["model_source"] or "")[:22]
        n_pap = int(row.get("paperclip_n_papers_found", 0))
        metric = metric_fmt.format(row["rank_metric"])
        label = (
            f"{src:22s}  {metric}  papers={n_pap}  "
            f"| {j}  | {tier}  | {dirn}"
        )
        ax.text(0.02, i, label, va="center", ha="left", fontsize=7.0, family="monospace")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["TF"].tolist(), fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [mpatches.Patch(color=JUDGE_COLORS[k], label=k) for k in JUDGE_ORDER]
    ax.legend(handles=handles, loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Wrote {png_path.relative_to(ROOT)}")


gremln_top25 = pd.read_csv(RESULTS / "btla_tf_gremln_top25.csv")
genie3_top25 = pd.read_csv(RESULTS / "btla_tf_genie3_top25.csv")

gremln_pc = build_panel_table(
    gremln_top25, model_source="GREmLN", sort_col="fold_enrichment", metric_label="FE"
)
genie3_pc = build_panel_table(
    genie3_top25, model_source="GENIE3", sort_col="genie3_score", metric_label="score"
)

gremln_csv = RESULTS / "btla_tf_gremln_top25_paperclip.csv"
genie3_csv = RESULTS / "btla_tf_genie3_top25_paperclip.csv"
gremln_pc.to_csv(gremln_csv, index=False)
genie3_pc.to_csv(genie3_csv, index=False)
print(f"Wrote {gremln_csv.relative_to(ROOT)} ({len(gremln_pc)} rows)")
print(f"Wrote {genie3_csv.relative_to(ROOT)} ({len(genie3_pc)} rows)")

display(gremln_pc)
display(genie3_pc)
""",
        "08d-build-tables",
    ),
    code(
        """plot_paperclip_matrix(
    gremln_pc,
    title=(
        f"08d GREmLN top-25 — Paperclip vs phenotype \\"{PAPERCLIP_PRIMARY_PHENOTYPE}\\" "
        f"({PAPERCLIP_N_SEARCH_TERMS} search terms/TF; rows by fold enrichment)"
    ),
    png_path=RESULTS / "btla_tf_gremln_top25_paperclip_matrix.png",
    metric_fmt="FE={:.2f}",
)

plot_paperclip_matrix(
    genie3_pc,
    title=(
        f"08d GENIE3 top-25 — Paperclip vs phenotype \\"{PAPERCLIP_PRIMARY_PHENOTYPE}\\" "
        f"({PAPERCLIP_N_SEARCH_TERMS} search terms/TF; rows by incoming score)"
    ),
    png_path=RESULTS / "btla_tf_genie3_top25_paperclip_matrix.png",
    metric_fmt="score={:.3f}",
)
""",
        "08d-plots",
    ),
    code(
        """# Legacy combined export for 08e (top-25 union, simplified columns)
legacy_rows = []
for _, row in pd.concat([gremln_pc, genie3_pc]).drop_duplicates("TF").iterrows():
    judged = row["paperclip_summary_judgement"]
    legacy_rows.append({
        "gene": row["TF"],
        "paperclip_query": PAPERCLIP_PRIMARY_PHENOTYPE,
        "evidence_strength": STRENGTH_MAP.get(judged, "not_reviewed"),
        "evidence_direction": row["paperclip_direction"],
        "key_papers_or_sources": row["paperclip_top_papers"][:500],
        "short_summary": (row["paperclip_short_rationale"] or judged)[:500],
        "confidence": row["paperclip_confidence_score"],
        "notes": f"status={row['paperclip_status']}; panel={row['model_source']}",
    })
paperclip_review = pd.DataFrame(legacy_rows).sort_values("gene")
paperclip_review.to_csv(RESULTS / "btla_tf_paperclip_literature_review.csv", index=False)
summary = (
    paperclip_review.groupby("evidence_strength", dropna=False)
    .size()
    .reset_index(name="n_tfs")
    .sort_values("n_tfs", ascending=False)
)
summary.to_csv(RESULTS / "btla_tf_paperclip_literature_summary.csv", index=False)
display(summary)
""",
        "08d-legacy-export",
    ),
]

# ---------------------------------------------------------------------------
# 08e
# ---------------------------------------------------------------------------
NB08E = [
    md(
        """# 08e — BTLA candidate multi-omics evidence

Candidate-level support from the BTLA multi-omics data package.

Evidence is preserved in **long form**; candidate summaries use layer-specific text, not single booleans.

**No model-winner claims.** CD4 validation and formal model-complementarity analysis are deferred.
""",
        "08e-title",
    ),
    code(
        """import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display

PADJ_MAX = 0.05
RNA_LFC_MIN = np.log2(1.5)
PROT_LFC_MIN = np.log2(1.3)


def find_repo_root(start: Path) -> Path:
    start = Path(start).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "results").is_dir() and (candidate / "notebooks").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate repository root")


ROOT = find_repo_root(Path.cwd())
RESULTS = ROOT / "results" / "btla_csls_multiomics"
MM = ROOT / "data" / "multiomics"

MECHANISM_NON_TF = [
    "PTPN11", "PTPN6", "CD3E", "LAT", "LCP2", "PRKCQ",
    "ACTR2", "ACTR3", "ABI1", "CALM1", "LCP1", "FLNB",
    "ANXA1", "EPS15L1", "MYH9", "NME2", "RAN", "MIF",
]

SYNAPSE_GENES = {
    "LCP1", "NME2", "CALM1", "MIF", "RAN", "MYH9", "ACTR2", "FLNB", "ANXA1",
    "ABI1", "WASF2", "CYFIP1", "NCKAP1", "BRK1", "ARPC1B", "ARPC2",
    "VAV1", "VAV3", "PAK1", "PAK2", "PAK4",
}
TRAFFICKING_GENES = {"EPS15L1", "EPS15", "CD3E", "BTLA", "PTPN11"}

candidates = pd.read_csv(RESULTS / "btla_tf_candidate_union.csv")
review_genes = sorted(set(candidates["gene"]) | set(MECHANISM_NON_TF))
long_rows = []


def add_row(**kwargs):
    long_rows.append(kwargs)


def support_from_p(adj_p, effect, lfc_min=RNA_LFC_MIN):
    if pd.isna(adj_p) or pd.isna(effect):
        return "not_measured"
    if adj_p >= PADJ_MAX or abs(effect) < lfc_min:
        return "not_significant"
    if adj_p < 0.01 and abs(effect) >= lfc_min * 1.5:
        return "strong"
    if adj_p < PADJ_MAX:
        return "moderate"
    return "weak"
""",
        "08e-setup",
    ),
    code(
        """# Transcriptomics (mRNA wide)
mrna_path = MM / "Transcriptomics" / "@Transcriptomics" / "Tables" / "DEG_wide_statistics.xlsx"
if mrna_path.exists():
    mrna = pd.read_excel(mrna_path, sheet_name=0)
    for prefix, contrast in [("BTLAvsTCR", "BTLA_TCR_vs_TCR"), ("TCRvsUC", "TCR_vs_UC")]:
        for tp in ["1h", "4h", "24h"]:
            fc, pa = f"{prefix}_{tp}_log2FoldChange", f"{prefix}_{tp}_padj"
            if fc not in mrna.columns:
                continue
            for _, r in mrna.iterrows():
                gene = str(r["gene"])
                if gene not in review_genes:
                    continue
                eff = r[fc]
                ap = r[pa]
                sl = support_from_p(ap, eff)
                add_row(
                    gene=gene, evidence_layer="transcriptomics", contrast=contrast,
                    timepoint=tp, condition="bulk_RNA", effect_size=eff,
                    direction="up" if eff > 0 else "down" if pd.notna(eff) else "",
                    adjusted_p=ap, phosphosite="", ip_condition="",
                    CRAPome_frequency=np.nan, tf_activity_score=np.nan,
                    kinase_activity_score=np.nan, bionic_cluster="",
                    source_file=str(mrna_path), direct_or_inferred="direct",
                    independent_or_derived="independent", support_level=sl,
                    notes="mRNA DEG wide",
                )
else:
    print(f"Missing: {mrna_path}")
""",
        "08e-transcript",
    ),
    code(
        """# Proteomics
prot_path = MM / "Proteomics" / "@Proteomics" / "Tables" / "WP_DEP_wide_statistics.xlsx"
if prot_path.exists():
    prot = pd.read_excel(prot_path, sheet_name=0)
    gene_col = "Gene" if "Gene" in prot.columns else "gene"
    for tp in ["2mn", "20mn", "4h", "24h"]:
        fc, pa = f"Btla_{tp}_logFC", f"Btla_{tp}_adj.P.Val"
        if fc not in prot.columns:
            continue
        for _, r in prot.iterrows():
            gene = str(r.get(gene_col, ""))
            if gene not in review_genes or gene == "nan":
                continue
            eff, ap = r[fc], r[pa]
            sl = support_from_p(ap, eff, lfc_min=PROT_LFC_MIN)
            add_row(
                gene=gene, evidence_layer="proteomics", contrast="BTLA_TCR_vs_TCR",
                timepoint=tp, condition="whole_proteome", effect_size=eff,
                direction="up" if eff > 0 else "down" if pd.notna(eff) else "",
                adjusted_p=ap, phosphosite="", ip_condition="",
                CRAPome_frequency=np.nan, tf_activity_score=np.nan,
                kinase_activity_score=np.nan, bionic_cluster="",
                source_file=str(prot_path), direct_or_inferred="direct",
                independent_or_derived="independent", support_level=sl,
                notes="Btla_* columns = BTLA vs TCR",
            )

# Phosphoproteomics
phos_path = MM / "Phosphoproteomics" / "@Phosphoproteomics" / "@Tables" / "DEPPs_All_statistics.xlsx"
if phos_path.exists():
    xls = pd.ExcelFile(phos_path)
    for sheet in xls.sheet_names:
        if not sheet.startswith("Btla_"):
            continue
        tp = sheet.replace("Btla_", "")
        df = pd.read_excel(phos_path, sheet_name=sheet)
        for _, r in df.iterrows():
            gene = str(r.get("Gene", ""))
            if gene not in review_genes or gene == "nan":
                continue
            eff, ap = r.get("logFC"), r.get("adj.P.Val")
            sl = support_from_p(ap, eff, lfc_min=PROT_LFC_MIN)
            site = str(r.get("Gene_STY_canonical", ""))
            add_row(
                gene=gene, evidence_layer="phosphoproteomics", contrast="BTLA_TCR_vs_TCR",
                timepoint=tp, condition="phosphosite", effect_size=eff,
                direction="up" if eff > 0 else "down" if pd.notna(eff) else "",
                adjusted_p=ap, phosphosite=site, ip_condition="",
                CRAPome_frequency=np.nan, tf_activity_score=np.nan,
                kinase_activity_score=np.nan, bionic_cluster="",
                source_file=f"{phos_path}:{sheet}", direct_or_inferred="direct",
                independent_or_derived="independent", support_level=sl,
                notes="phosphosite-level DEP",
            )
""",
        "08e-prot-phos",
    ),
    code(
        """# co-IP
coip_path = MM / "coIP" / "@coIP" / "@Tables" / "@BTLA_coIP_signif_wide.xlsx"
if coip_path.exists():
    coip = pd.read_excel(coip_path, sheet_name=0)
    gene_col = "Gene" if "Gene" in coip.columns else "gene"
    for col in coip.columns:
        if col in {gene_col, "protein"}:
            continue
        for _, r in coip.iterrows():
            gene = str(r.get(gene_col, ""))
            if gene not in review_genes or gene == "nan":
                continue
            val = r[col]
            if pd.isna(val):
                continue
            sl = "moderate" if abs(val) > 2 else "weak"
            add_row(
                gene=gene, evidence_layer="coIP", contrast="BTLA_coIP",
                timepoint=col.split("_")[-1] if "_" in col else "",
                condition=col, effect_size=val,
                direction="enriched" if val > 0 else "depleted",
                adjusted_p=np.nan, phosphosite="", ip_condition=col,
                CRAPome_frequency=np.nan, tf_activity_score=np.nan,
                kinase_activity_score=np.nan, bionic_cluster="",
                source_file=str(coip_path), direct_or_inferred="direct",
                independent_or_derived="independent", support_level=sl,
                notes="limma t-statistic",
            )

# TF activity (decoupleR ULM)
tfact_path = MM / "Transcriptomics" / "@Transcriptomics" / "Tables" / "TFactivitiesALL.xlsx"
if tfact_path.exists():
    tfa = pd.read_excel(tfact_path, sheet_name=0)
    for prefix, contrast in [("BTLAvsTCR", "BTLA_TCR_vs_TCR"), ("TCRvsUC", "TCR_vs_UC"), ("BTLA_vsUC", "BTLA_TCR_vs_UC")]:
        for tp in ["1h", "4h", "24h"]:
            sc, pv = f"{prefix}_{tp}_score", f"{prefix}_{tp}_p_value"
            if sc not in tfa.columns:
                continue
            for _, r in tfa.iterrows():
                gene = str(r["source"])
                if gene not in review_genes:
                    continue
                score, pval = r[sc], r[pv]
                sl = "moderate" if pd.notna(pval) and pval < PADJ_MAX else "not_significant"
                add_row(
                    gene=gene, evidence_layer="tf_activity", contrast=contrast,
                    timepoint=tp, condition="decoupleR_ULM", effect_size=score,
                    direction="up" if score > 0 else "down" if pd.notna(score) else "",
                    adjusted_p=pval, phosphosite="", ip_condition="",
                    CRAPome_frequency=np.nan, tf_activity_score=score,
                    kinase_activity_score=np.nan, bionic_cluster="",
                    source_file=str(tfact_path), direct_or_inferred="inferred",
                    independent_or_derived="derived", support_level=sl,
                    notes="TF activity inference from transcriptome",
                )

# Kinase ULM
kin_path = MM / "Phosphoproteomics" / "@Phosphoproteomics" / "@Tables" / "@kinases_ulm_wide.xlsx"
if kin_path.exists():
    kin = pd.read_excel(kin_path, sheet_name=0)
    for col in kin.columns:
        if not col.endswith("_score"):
            continue
        for _, r in kin.iterrows():
            gene = str(r["source"])
            if gene not in review_genes:
                continue
            score = r[col]
            pv_col = col.replace("_score", "_p_value")
            pval = r[pv_col] if pv_col in kin.columns else np.nan
            sl = "moderate" if pd.notna(pval) and pval < PADJ_MAX else "not_significant"
            tp = col.split("_")[1] if "_" in col else ""
            add_row(
                gene=gene, evidence_layer="kinase_activity", contrast="BTLA_TCR_vs_TCR",
                timepoint=tp, condition="kinase_ULM", effect_size=score,
                direction="up" if score > 0 else "down" if pd.notna(score) else "",
                adjusted_p=pval, phosphosite="", ip_condition="",
                CRAPome_frequency=np.nan, tf_activity_score=np.nan,
                kinase_activity_score=score, bionic_cluster="",
                source_file=str(kin_path), direct_or_inferred="inferred",
                independent_or_derived="derived", support_level=sl,
                notes="kinase activity ULM",
            )
""",
        "08e-coip-tf-kinase",
    ),
    code(
        """# BIONIC / GNN (unpack zip if needed)
bionic_zip = MM / "GNN BIONIC Integration-20260621T090910Z-3-001.zip"
bionic_dir = MM / "bionic"


def _find_bionic_umap(base: Path) -> Path | None:
    if not base.exists():
        return None
    matches = sorted(base.glob("**/R_GNN_Umap.xlsx"))
    return matches[0] if matches else None


umap_path = _find_bionic_umap(bionic_dir)
if bionic_zip.exists() and umap_path is None:
    bionic_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bionic_zip, "r") as zf:
        zf.extractall(bionic_dir)
    umap_path = _find_bionic_umap(bionic_dir)
    print(f"Extracted BIONIC zip to {bionic_dir}")
if umap_path is not None:
    print(f"Using BIONIC UMAP: {umap_path.relative_to(ROOT)}")

if umap_path is not None and umap_path.exists():
    bionic = pd.read_excel(umap_path, sheet_name=0)
    gene_col = next((c for c in bionic.columns if str(c).lower() in {"gene", "genes", "symbol"}), None)
    cluster_col = next((c for c in bionic.columns if "cluster" in str(c).lower()), None)
    if gene_col and cluster_col:
        bionic = bionic.drop_duplicates(subset=[gene_col], keep="first")
        for _, r in bionic.iterrows():
            gene = str(r[gene_col])
            if gene not in review_genes:
                continue
            add_row(
                gene=gene, evidence_layer="bionic_gnn", contrast="BIONIC_module",
                timepoint="", condition="GNN_UMAP", effect_size=np.nan,
                direction="", adjusted_p=np.nan, phosphosite="", ip_condition="",
                CRAPome_frequency=np.nan, tf_activity_score=np.nan,
                kinase_activity_score=np.nan, bionic_cluster=str(r[cluster_col]),
                source_file=str(umap_path), direct_or_inferred="inferred",
                independent_or_derived="derived", support_level="moderate",
                notes="BIONIC GNN cluster assignment",
            )
    else:
        print("BIONIC file present but gene/cluster columns not identified")
else:
    for gene in review_genes:
        add_row(
            gene=gene, evidence_layer="bionic_gnn", contrast="BIONIC_module",
            timepoint="", condition="", effect_size=np.nan, direction="",
            adjusted_p=np.nan, phosphosite="", ip_condition="",
            CRAPome_frequency=np.nan, tf_activity_score=np.nan,
            kinase_activity_score=np.nan, bionic_cluster="",
            source_file=str(bionic_zip) if bionic_zip.exists() else "",
            direct_or_inferred="inferred", independent_or_derived="derived",
            support_level="not_measured", notes="BIONIC data not available",
        )

# Early synapse / trafficking hypothesis (annotation tier)
for gene in review_genes:
    if gene in SYNAPSE_GENES:
        add_row(
            gene=gene, evidence_layer="early_synapse_trafficking", contrast="hypothesis_module",
            timepoint="", condition="synapse_architecture", effect_size=np.nan,
            direction="", adjusted_p=np.nan, phosphosite="", ip_condition="",
            CRAPome_frequency=np.nan, tf_activity_score=np.nan,
            kinase_activity_score=np.nan, bionic_cluster="",
            source_file="inline_module_list", direct_or_inferred="inferred",
            independent_or_derived="hypothesis", support_level="hypothesis_only",
            notes="synapse architecture module gene",
        )
    if gene in TRAFFICKING_GENES:
        add_row(
            gene=gene, evidence_layer="early_synapse_trafficking", contrast="hypothesis_module",
            timepoint="", condition="trafficking", effect_size=np.nan,
            direction="", adjusted_p=np.nan, phosphosite="", ip_condition="",
            CRAPome_frequency=np.nan, tf_activity_score=np.nan,
            kinase_activity_score=np.nan, bionic_cluster="",
            source_file="inline_module_list", direct_or_inferred="inferred",
            independent_or_derived="hypothesis", support_level="hypothesis_only",
            notes="trafficking module gene",
        )

long_evidence = pd.DataFrame(long_rows)
long_evidence.to_csv(RESULTS / "btla_candidate_multiomics_long_evidence.csv", index=False)
print(f"Long evidence rows: {len(long_evidence)}")
display(long_evidence.head(10))
""",
        "08e-bionic-synapse",
    ),
    code(
        """STRONG_LEVELS = {"strong", "moderate"}


def summarise_layer(df, layer):
    sub = df[(df["gene"] == gene) & (df["evidence_layer"] == layer)]
    hits = sub[sub["support_level"].isin(STRONG_LEVELS)]
    if hits.empty:
        sig = sub[sub["support_level"] == "not_significant"]
        if not sig.empty:
            return "not_significant"
        hyp = sub[sub["support_level"] == "hypothesis_only"]
        if not hyp.empty:
            return "hypothesis_only"
        return "none"
    parts = []
    for _, r in hits.iterrows():
        parts.append(
            f"{r.get('timepoint','') or ''} {r.get('contrast','')}: {r.get('direction','')} "
            f"(effect={r.get('effect_size','')}, padj={r.get('adjusted_p','')})".strip()
        )
    return "; ".join(parts[:3])


def overall_support(layer_summaries: dict) -> str:
    vals = [v for k, v in layer_summaries.items() if k != "early_synapse_trafficking"]
    strong = sum(1 for v in vals if v not in {"none", "not_significant", "not_measured", "hypothesis_only", ""})
    if strong >= 3:
        return "strong"
    if strong >= 1:
        return "moderate"
    if any(v == "hypothesis_only" for v in layer_summaries.values()):
        return "weak"
    return "none"


summary_rows = []
for gene in review_genes:
    sub = long_evidence[long_evidence["gene"] == gene]
    layers = [
        "transcriptomics", "proteomics", "phosphoproteomics", "coIP",
        "tf_activity", "kinase_activity", "bionic_gnn", "early_synapse_trafficking",
    ]
    layer_summaries = {ly: summarise_layer(sub, ly) for ly in layers}
    independent = sub[
        (sub["independent_or_derived"] == "independent")
        & (sub["support_level"].isin(STRONG_LEVELS))
    ]["evidence_layer"].nunique()
    strongest = ""
    best = 0
    for ly, txt in layer_summaries.items():
        if txt not in {"none", "not_significant", "not_measured", ""}:
            score = 2 if "strong" in str(sub.loc[sub["evidence_layer"] == ly, "support_level"].values) else 1
            if score >= best:
                best = score
                strongest = ly
    cand_row = candidates[candidates["gene"] == gene]
    summary_rows.append({
        "gene": gene,
        "is_tf": bool(cand_row["is_tf"].iloc[0]) if len(cand_row) else False,
        "candidate_categories": cand_row["candidate_categories"].iloc[0] if len(cand_row) else "",
        "transcript_support": layer_summaries["transcriptomics"],
        "protein_support": layer_summaries["proteomics"],
        "phosphosite_support": layer_summaries["phosphoproteomics"],
        "coip_support": layer_summaries["coIP"],
        "tf_activity_support": layer_summaries["tf_activity"],
        "kinase_activity_support": layer_summaries["kinase_activity"],
        "bionic_support": layer_summaries["bionic_gnn"],
        "early_synapse_trafficking_support": layer_summaries["early_synapse_trafficking"],
        "strongest_support_layer": strongest,
        "independent_support": independent,
        "overall_multiomics_support": overall_support(layer_summaries),
        "notes": "",
    })

omics_summary = pd.DataFrame(summary_rows)
mechanism_summary = omics_summary[omics_summary["gene"].isin(MECHANISM_NON_TF)].copy()

omics_summary.to_csv(RESULTS / "btla_candidate_multiomics_summary.csv", index=False)
mechanism_summary.to_csv(RESULTS / "btla_mechanism_gene_multiomics_summary.csv", index=False)

display(omics_summary.head(20))
display(mechanism_summary)
""",
        "08e-summary",
    ),
    md(
        """## Multi-omics evidence matrix (top-25 tables)

Each column is one **evidence layer** for the BTLA_TCR_vs_TCR programme. Cell labels are compact summaries of the strongest hit in that layer:

| Layer | What it measures | Source | Independent? |
|-------|------------------|--------|----------------|
| **mRNA** | Bulk RNA log2FC (1h/4h/24h) | `DEG_wide_statistics.xlsx` | Yes |
| **Protein** | Whole-proteome BTLA vs TCR logFC | `WP_DEP_wide_statistics.xlsx` | Yes |
| **Phospho** | Phosphosite logFC | `DEPPs_All_statistics.xlsx` | Yes |
| **co-IP** | BTLA co-immunoprecipitation enrichment | `BTLA_coIP_signif_wide.xlsx` | Yes |
| **TF activity** | decoupleR ULM TF activity score | `TFactivitiesALL.xlsx` | Derived (transcriptome) |
| **Kinase** | Kinase ULM from phosphoproteomics | `@kinases_ulm_wide.xlsx` | Derived (phospho) |
| **BIONIC** | GNN cluster assignment | `R_GNN_Umap.xlsx` | Derived (integrative) |
| **Synapse** | Curated synapse/trafficking module | inline gene list | Hypothesis only |

**Cell codes:** `++` = strong, `·` = moderate, `ns` = measured but not significant, `—` = no data. Arrows = direction (↑/↓). Timepoint prefix when available (e.g. `4h↓`).

### Focused TF-activity matrix (below)

The combined **TF activity** column pools all contrasts (BTLA blockade, TCR stimulation, BTLA vs unstim). Many top-25 hits are driven by **TCRvsUC** (activation) rather than **BTLAvsTCR** (blockade). The focused variant splits TF activity into:

| Column | Contrast | Interpretation |
|--------|----------|----------------|
| **TF act BTLA** | `BTLA_TCR_vs_TCR` | TF programme change under BTLA blockade |
| **TF act TCR** | `TCR_vs_UC` | TF programme change under TCR stimulation (context) |
""",
        "08e-evidence-md",
    ),
    code(
        """import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

EVIDENCE_LAYERS = [
    ("mRNA", "transcriptomics", None),
    ("Protein", "proteomics", None),
    ("Phospho", "phosphoproteomics", None),
    ("co-IP", "coIP", None),
    ("TF activity", "tf_activity", None),
    ("Kinase", "kinase_activity", None),
    ("BIONIC", "bionic_gnn", None),
    ("Synapse", "early_synapse_trafficking", None),
]
# TF activity split by contrast — avoids TCRvsUC activation hits masking BTLA blockade signal.
EVIDENCE_LAYERS_FOCUS = [
    ("mRNA", "transcriptomics", None),
    ("Protein", "proteomics", None),
    ("Phospho", "phosphoproteomics", None),
    ("co-IP", "coIP", None),
    ("TF act BTLA", "tf_activity", "BTLA_TCR_vs_TCR"),
    ("TF act TCR", "tf_activity", "TCR_vs_UC"),
    ("Kinase", "kinase_activity", None),
    ("BIONIC", "bionic_gnn", None),
    ("Synapse", "early_synapse_trafficking", None),
]
SUPPORT_COLORS = {
    "strong": "#2d6a4f",
    "moderate": "#95d5b2",
    "not_significant": "#e9ecef",
    "hypothesis_only": "#ffd166",
    "not_measured": "#f8f9fa",
    "none": "#ffffff",
}
SUPPORT_ORDER = ["strong", "moderate", "not_significant", "hypothesis_only", "not_measured", "none"]


def _compact_layer_evidence(
    gene: str, layer_key: str, contrast: str | None = None,
) -> tuple[str, str]:
    # Return (display_label, support_tier) for one gene x layer.
    sub = long_evidence[(long_evidence["gene"] == gene) & (long_evidence["evidence_layer"] == layer_key)]
    if contrast is not None:
        sub = sub[sub["contrast"] == contrast]
    if sub.empty:
        return "—", "none"
    hits = sub[sub["support_level"].isin(STRONG_LEVELS)].copy()
    if not hits.empty:
        hits = hits.assign(
            _ord=hits["support_level"].map({"strong": 0, "moderate": 1}),
        ).sort_values(["_ord", "adjusted_p"], na_position="last")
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


def build_multiomics_matrix(
    rank_df: pd.DataFrame,
    rank_col: str,
    score_col: str,
    score_fmt: str,
    panel: str,
    evidence_layers: list | None = None,
) -> pd.DataFrame:
    layers = evidence_layers or EVIDENCE_LAYERS
    rows = []
    tier_grid = []
    for _, r in rank_df.iterrows():
        gene = r["gene"]
        row = {
            "TF": gene,
            "rank": int(r[rank_col]) if pd.notna(r[rank_col]) else "",
            "score": round(float(r[score_col]), 4) if pd.notna(r[score_col]) else np.nan,
            "seed": bool(r.get("is_BTLA_vs_TCR_seed", False)),
        }
        tiers = []
        for col_name, layer_key, contrast in layers:
            label, tier = _compact_layer_evidence(gene, layer_key, contrast=contrast)
            row[col_name] = label
            tiers.append(tier)
        om = omics_summary.loc[omics_summary["gene"] == gene]
        row["overall"] = om["overall_multiomics_support"].iloc[0] if len(om) else "none"
        rows.append(row)
        tier_grid.append(tiers)
    out = pd.DataFrame(rows)
    out.attrs["tier_grid"] = tier_grid
    out.attrs["panel"] = panel
    out.attrs["score_fmt"] = score_fmt
    out.attrs["layer_cols"] = [c for c, _, _ in layers]
    return out


def plot_multiomics_matrix(matrix_df: pd.DataFrame, title: str, png_path: Path) -> None:
    layer_cols = matrix_df.attrs.get("layer_cols", [c for c, _, _ in EVIDENCE_LAYERS])
    n = len(matrix_df)
    fig_w = max(12, 2 + len(layer_cols) * 1.1)
    fig, ax = plt.subplots(figsize=(fig_w, max(6, n * 0.32)))
    tier_grid = matrix_df.attrs["tier_grid"]
    for i, (_, row) in enumerate(matrix_df.iterrows()):
        seed = "*" if row["seed"] else " "
        y_label = f"{row['TF']}{seed}"
        ax.text(-0.01, i, y_label, va="center", ha="right", fontsize=8, family="monospace",
                transform=ax.get_yaxis_transform())
        for j, col in enumerate(layer_cols):
            tier = tier_grid[i][j]
            color = SUPPORT_COLORS.get(tier, "#ffffff")
            ax.add_patch(plt.Rectangle((j, i - 0.4), 0.95, 0.8, facecolor=color, edgecolor="#dee2e6"))
            ax.text(j + 0.48, i, str(row[col]), va="center", ha="center", fontsize=6.5, family="monospace")
        # overall column
        j = len(layer_cols)
        ov = row["overall"]
        ov_color = {"strong": "#2d6a4f", "moderate": "#95d5b2", "weak": "#ffd166"}.get(ov, "#f8f9fa")
        ax.add_patch(plt.Rectangle((j, i - 0.4), 0.95, 0.8, facecolor=ov_color, edgecolor="#dee2e6"))
        ax.text(j + 0.48, i, ov, va="center", ha="center", fontsize=6.5, family="monospace")
    ax.set_xlim(-0.5, len(layer_cols) + 0.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_xticks([j + 0.48 for j in range(len(layer_cols) + 1)])
    ax.set_xticklabels(layer_cols + ["overall"], rotation=45, ha="right", fontsize=8)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [mpatches.Patch(color=SUPPORT_COLORS[k], label=k) for k in SUPPORT_ORDER]
    ax.legend(handles=handles, loc="lower right", fontsize=7, frameon=True, title="support")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Wrote {png_path.relative_to(ROOT)}")


gre_rank = pd.read_csv(RESULTS / "btla_tf_gremln_top25.csv")
gen_rank = pd.read_csv(RESULTS / "btla_tf_genie3_top25.csv")

gre_matrix = build_multiomics_matrix(gre_rank, "gremln_csls_rank", "fold_enrichment", "FE={:.2f}", "GREmLN")
gen_matrix = build_multiomics_matrix(gen_rank, "genie3_rank", "genie3_score", "score={:.3f}", "GENIE3")

gre_matrix.to_csv(RESULTS / "btla_tf_gremln_top25_multiomics_matrix.csv", index=False)
gen_matrix.to_csv(RESULTS / "btla_tf_genie3_top25_multiomics_matrix.csv", index=False)

print("GREmLN top-25 multi-omics evidence matrix:")
display(gre_matrix)
plot_multiomics_matrix(
    gre_matrix,
    title="08e GREmLN top-25 — multi-omics evidence per layer (* = BTLA seed)",
    png_path=RESULTS / "btla_tf_gremln_top25_multiomics_matrix.png",
)

print("\\nGENIE3 top-25 multi-omics evidence matrix:")
display(gen_matrix)
plot_multiomics_matrix(
    gen_matrix,
    title="08e GENIE3 top-25 — multi-omics evidence per layer (* = BTLA seed)",
    png_path=RESULTS / "btla_tf_genie3_top25_multiomics_matrix.png",
)

# Focused variant: TF activity split by contrast (BTLA blockade vs TCR stimulation)
gre_focus = build_multiomics_matrix(
    gre_rank, "gremln_csls_rank", "fold_enrichment", "FE={:.2f}", "GREmLN",
    evidence_layers=EVIDENCE_LAYERS_FOCUS,
)
gen_focus = build_multiomics_matrix(
    gen_rank, "genie3_rank", "genie3_score", "score={:.3f}", "GENIE3",
    evidence_layers=EVIDENCE_LAYERS_FOCUS,
)
gre_focus.to_csv(RESULTS / "btla_tf_gremln_top25_multiomics_matrix_focus.csv", index=False)
gen_focus.to_csv(RESULTS / "btla_tf_genie3_top25_multiomics_matrix_focus.csv", index=False)

print("\\nGREmLN top-25 — focused TF activity (BTLA blockade vs TCR stimulation):")
display(gre_focus)
plot_multiomics_matrix(
    gre_focus,
    title="08e GREmLN top-25 — focused matrix (TF act split: BTLA vs TCR) (* = seed)",
    png_path=RESULTS / "btla_tf_gremln_top25_multiomics_matrix_focus.png",
)

print("\\nGENIE3 top-25 — focused TF activity (BTLA blockade vs TCR stimulation):")
display(gen_focus)
plot_multiomics_matrix(
    gen_focus,
    title="08e GENIE3 top-25 — focused matrix (TF act split: BTLA vs TCR) (* = seed)",
    png_path=RESULTS / "btla_tf_genie3_top25_multiomics_matrix_focus.png",
)
""",
        "08e-evidence-matrix",
    ),
    code(
        """# Integrated evidence: rankings + Paperclip (08d) + multi-omics
rank_matrix = pd.read_csv(RESULTS / "btla_vs_tcr_tf_rank_matrix.csv")
top25_union = pd.read_csv(RESULTS / "btla_tf_top25_union.csv")
gre_pc = pd.read_csv(RESULTS / "btla_tf_gremln_top25_paperclip.csv")
gen_pc = pd.read_csv(RESULTS / "btla_tf_genie3_top25_paperclip.csv")

pc_cols = [
    "paperclip_summary_judgement", "paperclip_evidence_tier", "paperclip_direction",
    "paperclip_n_papers_found", "paperclip_short_rationale",
]
paperclip = (
    pd.concat([
        gre_pc[["TF"] + pc_cols].rename(columns={"TF": "gene"}),
        gen_pc[["TF"] + pc_cols].rename(columns={"TF": "gene"}),
    ])
    .drop_duplicates("gene")
)

integrated = (
    top25_union
    .merge(paperclip, on="gene", how="left")
    .merge(
        omics_summary[[
            "gene", "overall_multiomics_support", "strongest_support_layer",
            "independent_support", "transcript_support", "tf_activity_support",
        ]],
        on="gene", how="left",
    )
    .sort_values(["gremln_csls_rank", "genie3_rank"], na_position="last")
)
integrated.to_csv(RESULTS / "btla_top25_integrated_evidence.csv", index=False)

g_top = rank_matrix.nsmallest(10, "gremln_csls_rank")[["gene", "gremln_csls_rank", "is_BTLA_vs_TCR_seed"]]
j_top = rank_matrix.nsmallest(10, "genie3_rank")[["gene", "genie3_rank", "is_BTLA_vs_TCR_seed"]]
both = set(rank_matrix.nsmallest(25, "gremln_csls_rank")["gene"]) & set(rank_matrix.nsmallest(25, "genie3_rank")["gene"])

STRONG_PC = {"strong", "moderate"}
pc_strong = integrated[integrated["paperclip_summary_judgement"].isin(STRONG_PC)].sort_values("gene")
om_strong = integrated[integrated["overall_multiomics_support"].isin(["strong", "moderate"])].sort_values("gene")
both_support = integrated[
    integrated["paperclip_summary_judgement"].isin(STRONG_PC)
    & integrated["overall_multiomics_support"].isin(["strong", "moderate"])
].sort_values("gene")

syn_supported = mechanism_summary[
    mechanism_summary["early_synapse_trafficking_support"].str.contains("hypothesis|moderate|strong", na=False)
]["gene"].tolist()

print("=== Descriptive summary (no model-winner claims) ===")
print("\\nTop GREmLN CSLS:")
display(g_top)
print("\\nTop GENIE3 (incoming):")
display(j_top)
print(f"\\nIn both top-25: {sorted(both)}")
print(f"\\nSeed TFs in GREmLN top-10: {g_top.loc[g_top.is_BTLA_vs_TCR_seed, 'gene'].tolist()}")
print(f"Seed TFs in GENIE3 top-10: {j_top.loc[j_top.is_BTLA_vs_TCR_seed, 'gene'].tolist()}")
print("\\nPaperclip (08d) — strong/moderate literature support:")
display(pc_strong[[
    "gene", "in_GREmLN_top25", "in_GENIE3_top25",
    "paperclip_summary_judgement", "paperclip_evidence_tier", "paperclip_n_papers_found",
]].head(20))

print("\\nMulti-omics — strong/moderate orthogonal support:")
display(om_strong[[
    "gene", "overall_multiomics_support", "strongest_support_layer", "independent_support",
]].head(20))

print("\\nBoth literature + multi-omics support (top-25 union):")
display(both_support[[
    "gene", "in_GREmLN_top25", "in_GENIE3_top25",
    "paperclip_summary_judgement", "overall_multiomics_support", "strongest_support_layer",
]])
print(f"\\nMechanism genes with synapse/trafficking annotation: {syn_supported}")
print("\\nDeferred: CD4 CRISPRi validation; formal GREmLN vs GENIE3 complementarity benchmarking.")
""",
        "08e-final",
    ),
    md(
        """## Final summary

This notebook completes the descriptive BTLA CSLS multi-omics review iteration.

- **GREmLN CSLS** and **GENIE3** provide complementary candidate rankings; no method is declared superior here.
- **08d Paperclip** grades (phenotype: TCR inhibition) are merged per gene; see `btla_top25_integrated_evidence.csv`.
- **Seed transcription factors** in the top ranks are flagged — they are response genes in the DEG panel, not standalone model discoveries.
- **Multi-omics** supplies orthogonal layer-specific support; strongest candidates have both literature and measured support.
- **CD4 validation** and **held-out recovery benchmarking** remain for a later iteration.
""",
        "08e-final-md",
    ),
]


def main():
    NB_DIR.mkdir(parents=True, exist_ok=True)
    write_nb("08a_BTLA_4h_DEG_registry.ipynb", NB08A)
    write_nb("08b_BTLA_vs_TCR_TF_rankings_CSLS_GENIE3.ipynb", NB08B)
    write_nb("08c_BTLA_TF_candidate_union.ipynb", NB08C)
    write_nb("08d_BTLA_TF_Paperclip_literature_review.ipynb", NB08D)
    write_nb("08e_BTLA_candidate_multiomics_evidence.ipynb", NB08E)


if __name__ == "__main__":
    main()
