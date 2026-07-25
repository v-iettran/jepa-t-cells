#!/usr/bin/env python3
"""Generate NB-06 notebook (06_model_cards.ipynb).

Simple model-card table for the three TF-recovery pipelines (GENIE3 CD8,
GENIE3 CD4, GREmLN), computing dataset / GRN size / BTLA-DEG coverage live.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks/Benchmark_BTLA_TF_Recovery/06_model_cards.ipynb"


def md(src: str, cell_id: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str, cell_id: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


cells = [
    md(
        """# Benchmark 06 — Model cards (three TF-recovery pipelines)

A simple reference table describing each model used in the BTLA-DEG TF-recovery benchmark: dataset, GRN representation, size, and **how much of the BTLA DEG panel each model's gene universe covers**.

| # | Model | Dataset | Representation |
| --- | --- | --- | --- |
| 01 | **GENIE3 CD8** | huARdb v2 CD8 atlas | directed regulator→target edges |
| 02 | **GENIE3 CD4** | CZI CD4 Perturb-seq (Stim8hr NTC) | directed regulator→target edges |
| 03a | **GREmLN** | CZI CD4 Perturb-seq (Stim8hr NTC), zero-shot | 512-dim gene embedding (cosine NN) |

CD8 GENIE3 contributes **two graph flavours** to the benchmark (4k-HVG and 250k SCENIC), so both are listed. Coverage is the fraction of the BTLA-vsUC 4h DEG panel present in each model's gene universe — a ceiling on how many BTLA DEGs a model could possibly recover.

**Output:** `results/nb06_model_cards.csv`.
""",
        "nb06-title",
    ),
    code(
        """## Setup
from pathlib import Path
import sys

import anndata as ad
import pandas as pd

def _find_root(start: Path) -> Path:
    start = Path(start).resolve()
    for c in [start, *start.parents]:
        if (c / "results").is_dir() and (c / "notebooks").is_dir():
            return c
    return start

ROOT = _find_root(Path.cwd())
RES = ROOT / "results"

sys.path.insert(0, str(ROOT / "src"))
from tcell.benchmark import load_btla_vsUC_4h_degs

deg_set = load_btla_vsUC_4h_degs(ROOT)
N_DEG = len(deg_set)

CD4_RUN = (ROOT / "runs" / "genie3_cd4" / "LAST_RUN_ID.txt").read_text().strip()
CD8_GRN_4K = ROOT / "runs" / "genie3" / "2026-02-28_cd8atlas_v01" / "grn_edges.tsv"
CD8_GRN_250K = (
    ROOT / "runs" / "scenic_full_genes" / "2026-03-28_scenic_full_genes_v02"
    / "scenic_work" / "scenic_adjacencies.tsv"
)
CD4_GRN = ROOT / "runs" / "genie3_cd4" / CD4_RUN / "grn_edges.tsv"
GREMLN_EMB = ROOT / "runs" / "gremln_cd4_inf_cd8ckpt" / CD4_RUN / "gremln_gene_emb.h5ad"

OUT_CSV = RES / "nb06_model_cards.csv"
print(f"ROOT = {ROOT}")
print(f"BTLA DEG panel (BTLA_vsUC_4h): {N_DEG} genes")
print(f"CD4 run id: {CD4_RUN}")
""",
        "nb06-setup",
    ),
    code(
        """## Compute per-model GRN / embedding stats

def grn_universe_stats(path: Path) -> dict:
    \"\"\"Edges, regulators, targets, universe size and BTLA-DEG coverage for a GRN edge list.\"\"\"
    e = pd.read_csv(path, sep="\\t", usecols=["regulator", "target"]).astype(str)
    regs = set(e["regulator"]); tars = set(e["target"])
    universe = regs | tars
    covered = deg_set & universe
    return {
        "n_edges": len(e),
        "n_regulators": len(regs),
        "n_targets": len(tars),
        "n_genes_universe": len(universe),
        "btla_degs_covered": len(covered),
    }


def embedding_universe_stats(path: Path) -> dict:
    \"\"\"Embedded genes, dims and BTLA-DEG coverage for a GREmLN gene embedding (genes as obs).\"\"\"
    g = ad.read_h5ad(path, backed="r")
    name_col = next((c for c in ["hugo", "gene_name", "gene", "symbol"] if c in g.obs.columns), None)
    names = set(g.obs[name_col].astype(str)) if name_col else set(g.obs_names.astype(str))
    covered = deg_set & names
    return {
        "n_embedding_dims": int(g.n_vars),
        "n_regulators": None,
        "n_targets": None,
        "n_genes_universe": len(names),
        "btla_degs_covered": len(covered),
    }


MODELS = [
    dict(
        model="GENIE3 CD8 (4k HVG)", model_family="GENIE3 CD8",
        dataset="huARdb v2 GEX CD8 T-cell atlas", gene_panel="top-4k HVG",
        input_cells="precomputed CD8 atlas run",
        method="GENIE3 (tree-based GRN)", graph_representation="directed regulator->target edges",
        tf_scoring="score_tfs_by_grn (BTLA-DEG target count + hypergeom OR)",
        kind="grn", path=CD8_GRN_4K,
        notes="Lower-coverage baseline; sparse universe.",
    ),
    dict(
        model="GENIE3 CD8 (250k SCENIC)", model_family="GENIE3 CD8",
        dataset="huARdb v2 GEX CD8 T-cell atlas", gene_panel="full-gene (SCENIC cap 250k)",
        input_cells="precomputed CD8 atlas run",
        method="GENIE3 / SCENIC adjacencies", graph_representation="directed regulator->target edges",
        tf_scoring="score_tfs_by_grn (BTLA-DEG target count + hypergeom OR)",
        kind="grn", path=CD8_GRN_250K,
        notes="Higher coverage; most CD8 strong candidates come from this graph.",
    ),
    dict(
        model="GENIE3 CD4 (4k HVG)", model_family="GENIE3 CD4",
        dataset="CZI CD4 Perturb-seq (Stim8hr NTC)", gene_panel="top-4k HVG (hvg_only)",
        input_cells="303,457 Stim8hr NTC (HVG on 80k)",
        method="GENIE3 (tree-based GRN)", graph_representation="directed regulator->target edges",
        tf_scoring="score_tfs_by_grn (BTLA-DEG target count + hypergeom OR)",
        kind="grn", path=CD4_GRN,
        notes="Context-matched to CD4 CRISPRi validation (NB-05).",
    ),
    dict(
        model="GREmLN (CD4, zero-shot)", model_family="GREmLN",
        dataset="CZI CD4 Perturb-seq (Stim8hr NTC)", gene_panel="top-4k HVG (same as CD4 GENIE3)",
        input_cells="303,457 Stim8hr NTC (HVG on 80k)",
        method="GREmLN base foundation ckpt (CELLxGENE-trained), zero-shot inference",
        graph_representation="512-dim gene embedding (cosine NN)",
        tf_scoring="score_tfs_by_gene_emb (cosine>0.9, cap-100)",
        kind="emb", path=GREMLN_EMB,
        notes="No directed edges; association-based. Shares CD4 4k panel universe.",
    ),
]

rows = []
for m in MODELS:
    stats = grn_universe_stats(m["path"]) if m["kind"] == "grn" else embedding_universe_stats(m["path"])
    cov = stats["btla_degs_covered"]
    row = {
        "model": m["model"],
        "model_family": m["model_family"],
        "dataset": m["dataset"],
        "gene_panel": m["gene_panel"],
        "input_cells": m["input_cells"],
        "method": m["method"],
        "graph_representation": m["graph_representation"],
        "n_edges": stats.get("n_edges"),
        "n_embedding_dims": stats.get("n_embedding_dims"),
        "n_regulators": stats.get("n_regulators"),
        "n_targets": stats.get("n_targets"),
        "n_genes_universe": stats["n_genes_universe"],
        "btla_degs_in_panel": N_DEG,
        "btla_degs_covered": cov,
        "btla_coverage_pct": round(100 * cov / N_DEG, 1),
        "tf_scoring_metric": m["tf_scoring"],
        "notes": m["notes"],
    }
    rows.append(row)

model_cards = pd.DataFrame(rows)
model_cards.to_csv(OUT_CSV, index=False)
print(f"Wrote {OUT_CSV.relative_to(ROOT)}  ({len(model_cards)} model rows)")
""",
        "nb06-compute",
    ),
    code(
        """## Model cards table

if "model_cards" not in dir():
    model_cards = pd.read_csv(OUT_CSV)

CARD_VIEW = [
    "model", "dataset", "gene_panel", "method", "graph_representation",
    "n_edges", "n_embedding_dims", "n_regulators", "n_genes_universe",
    "btla_degs_covered", "btla_coverage_pct", "tf_scoring_metric",
]
view = model_cards[CARD_VIEW].copy()
try:
    display(  # noqa: F821
        view.style.format({
            "n_edges": "{:,.0f}", "n_embedding_dims": "{:,.0f}",
            "n_regulators": "{:,.0f}", "n_genes_universe": "{:,.0f}",
            "btla_coverage_pct": "{:.1f}%",
        }, na_rep="-").set_caption(
            f"BTLA-DEG TF-recovery model cards (panel = BTLA_vsUC_4h, {int(model_cards['btla_degs_in_panel'].iloc[0])} DEGs)"
        )
    )
except NameError:
    print(view.to_string(index=False))
""",
        "nb06-table",
    ),
    code(
        """## BTLA-DEG coverage bar chart

import matplotlib.pyplot as plt

if "model_cards" not in dir():
    model_cards = pd.read_csv(OUT_CSV)

family_colors = {
    "GENIE3 CD8": "#92c5de",
    "GENIE3 CD4": "#4393c3",
    "GREmLN": "#d6604d",
}
mc = model_cards.iloc[::-1]
colors = [family_colors.get(f, "#888888") for f in mc["model_family"]]

fig, ax = plt.subplots(figsize=(9, 4.2))
y = range(len(mc))
ax.barh(list(y), mc["btla_coverage_pct"], color=colors)
ax.set_yticks(list(y))
ax.set_yticklabels(mc["model"])
ax.set_xlabel(f"BTLA-DEG panel coverage (% of {int(model_cards['btla_degs_in_panel'].iloc[0])} genes in model universe)")
ax.set_title("NB-06 — BTLA DEG coverage by model")
ax.set_xlim(0, 100)
for i, (_, r) in enumerate(mc.iterrows()):
    ax.text(r["btla_coverage_pct"] + 1, i, f"{int(r['btla_degs_covered'])}/{int(r['btla_degs_in_panel'])} ({r['btla_coverage_pct']:.1f}%)", va="center", fontsize=8)
fig.tight_layout()
OUT_PNG = RES / "nb06_btla_coverage_chart.png"
fig.savefig(OUT_PNG, dpi=150)
plt.show()
print(f"Wrote {OUT_PNG.relative_to(ROOT)}")
""",
        "nb06-chart",
    ),
    md(
        """## Notes and caveats

- **Coverage is a ceiling, not a score.** It shows how many BTLA DEGs are even present in each model's gene universe; a model cannot recover a TF→DEG relationship for a DEG it never modelled.
- **CD8 has two graphs.** The 4k-HVG graph has a small universe (low coverage); the 250k SCENIC graph covers most DEGs. Both feed the benchmark's CD8 strong-candidate set.
- **GREmLN shares the CD4 4k panel**, so its universe and BTLA coverage match GENIE3 CD4 (45.3%). GREmLN differs in *representation* (gene embedding vs directed edges), not gene set.
- **Coverage is not specificity.** A larger universe (e.g. CD8 250k, 5M) mechanically raises coverage and can inflate naive odds ratios on near-universe regulators (see NB-01 caveats).
- **GREmLN has no regulators/edges** — `n_regulators`, `n_edges`, `n_targets` are blank; it is scored by cosine nearest-neighbours instead.
""",
        "nb06-notes",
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
