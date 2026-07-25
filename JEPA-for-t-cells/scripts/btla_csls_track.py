"""Run the BTLA CSLS TF-ranking track (08b logic) for a JEPA gene-embedding model.

Mirrors ``BulkFormer/BTLA_CSLS_multiomics/notebooks/08b_bulkformer_track.ipynb``:
cosine similarity -> CSLS (k=10) -> hypergeometric enrichment of BTLA_TCR_vs_TCR
4 h seeds among each gene's top-100 CSLS neighbours.

Expects per-model inputs under ``<out_root>/data/<model_slug>/``:
  embeddings.npy   float32 (N_genes, D)
  gene_ids.txt     one HUGO symbol per row

Writes to ``<out_root>/results/<model_slug>/``:
  btla_vs_tcr_<model>_csls_tf_ranking.csv
  btla_tf_<model>_top25.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, rankdata
from statsmodels.stats.multitest import multipletests

JEPA_ROOT = Path(__file__).resolve().parent.parent
CSLS_MULTIOMICS = JEPA_ROOT.parent / "BulkFormer" / "BTLA_CSLS_multiomics"
CSLS_K = 10
TOPN_NEIGHBOURS = 100


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_symbol_embeddings(npy_path: Path, ids_path: Path) -> tuple[list[str], np.ndarray]:
    X = np.load(npy_path).astype(np.float32)
    symbols = [line.strip() for line in ids_path.read_text().splitlines() if line.strip()]
    if len(symbols) != X.shape[0]:
        raise ValueError(f"row count mismatch: {len(symbols)} ids vs {X.shape[0]} embedding rows")
    seen: set[str] = set()
    genes: list[str] = []
    rows: list[int] = []
    for i, sym in enumerate(symbols):
        if sym and sym not in seen:
            seen.add(sym)
            genes.append(sym)
            rows.append(i)
    return genes, X[rows]


def cosine_similarity_matrix(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    Xn = (X / norms).astype(np.float32)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    return S


def compute_csls_matrix(S: np.ndarray, k: int = CSLS_K) -> np.ndarray:
    Sf = np.where(np.isfinite(S), S, -np.inf)
    rk = np.sort(Sf, axis=1)[:, -k:].mean(axis=1)
    return (2 * S - rk[:, None] - rk[None, :]).astype(np.float32)


def score_genes_by_seed_neighbours(
    genes: list[str],
    S: np.ndarray,
    seed_genes: set[str],
    model_slug: str,
    topn: int = TOPN_NEIGHBOURS,
) -> pd.DataFrame:
    score_col = f"{model_slug}_csls_score"
    fold_col = f"{model_slug}_fold_enrichment"
    p_col = f"{model_slug}_hypergeom_p"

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
        score_col: dcount,
        fold_col: fold,
        p_col: pval,
        "is_seed": is_seed,
    })
    return out.sort_values(score_col, ascending=False).reset_index(drop=True)


def run_track(
    model_slug: str,
    out_root: Path,
    csls_root: Path = CSLS_MULTIOMICS,
) -> dict:
    data_dir = out_root / "data" / model_slug
    results_dir = out_root / "results" / model_slug
    results_dir.mkdir(parents=True, exist_ok=True)

    emb_npy = data_dir / "embeddings.npy"
    gene_ids = data_dir / "gene_ids.txt"
    if not emb_npy.exists() or not gene_ids.exists():
        raise FileNotFoundError(f"missing embedding bundle under {data_dir}")

    deg_table = pd.read_csv(csls_root / "results/btla_csls_multiomics/btla_4h_deg_gene_level_table.csv")
    seeds_df = deg_table[deg_table["contrast_id"] == "BTLA_TCR_vs_TCR"].copy()
    seed_genes = set(seeds_df["gene"])
    seed_direction = dict(zip(seeds_df["gene"], seeds_df["direction"]))

    tf_list_path = csls_root / "resources/tf_lists/human_tfs_pySCENIC.txt"
    tfs = {
        line.strip()
        for line in tf_list_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }

    genes, X = load_symbol_embeddings(emb_npy, gene_ids)
    _log(f"[{model_slug}] genes={len(genes)} dim={X.shape[1]} seeds_in_vocab={len(seed_genes & set(genes))}")

    S_raw = cosine_similarity_matrix(X)
    S_csls = compute_csls_matrix(S_raw, k=CSLS_K)
    del S_raw

    ranked = score_genes_by_seed_neighbours(genes, S_csls, seed_genes, model_slug)
    tf_rank = ranked[ranked["gene"].isin(tfs)].copy()
    rank_col = f"{model_slug}_csls_rank"
    fdr_col = f"{model_slug}_fdr_bh"
    tf_rank[rank_col] = rankdata(-tf_rank[f"{model_slug}_csls_score"], method="dense").astype(int)
    if not tf_rank.empty:
        tf_rank[fdr_col] = multipletests(tf_rank[f"{model_slug}_hypergeom_p"].values, method="fdr_bh")[1]
    tf_rank["is_tf"] = True
    tf_rank["is_BTLA_vs_TCR_seed"] = tf_rank["gene"].isin(seed_genes)
    tf_rank["BTLA_vs_TCR_direction"] = tf_rank["gene"].map(
        lambda g: f"BTLA_{seed_direction[g]}" if g in seed_direction else "not_seed"
    )

    out_cols = [
        "gene", "is_tf", "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
        f"{model_slug}_csls_score", rank_col,
        f"{model_slug}_fold_enrichment", f"{model_slug}_hypergeom_p", fdr_col,
    ]
    ranking_path = results_dir / f"btla_vs_tcr_{model_slug}_csls_tf_ranking.csv"
    tf_rank[out_cols].to_csv(ranking_path, index=False)

    top25_cols = [
        "gene", rank_col, f"{model_slug}_csls_score",
        f"{model_slug}_fold_enrichment", f"{model_slug}_hypergeom_p", fdr_col,
        "is_BTLA_vs_TCR_seed", "BTLA_vs_TCR_direction",
    ]
    top25 = tf_rank.nsmallest(25, rank_col)[top25_cols].reset_index(drop=True)
    top25_path = results_dir / f"btla_tf_{model_slug}_top25.csv"
    top25.to_csv(top25_path, index=False)

    seeds_in_top25 = top25.loc[top25["is_BTLA_vs_TCR_seed"], "gene"].tolist()
    summary = {
        "model_slug": model_slug,
        "n_genes": len(genes),
        "embedding_dim": int(X.shape[1]),
        "n_tfs_ranked": int(len(tf_rank)),
        "n_seeds_in_vocab": int(len(seed_genes & set(genes))),
        "top5": top25.head(5)[["gene", f"{model_slug}_fold_enrichment"]].to_dict(orient="records"),
        "seeds_in_top25": seeds_in_top25,
        "ranking_csv": str(ranking_path),
        "top25_csv": str(top25_path),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    summary_path = results_dir / f"{model_slug}_csls_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    _log(f"[{model_slug}] ranked {len(tf_rank)} TFs; top-25 -> {top25_path}")
    _log(f"[{model_slug}] top-5: {top25.head(5)['gene'].tolist()}")
    if seeds_in_top25:
        _log(f"[{model_slug}] seed TFs in top-25: {seeds_in_top25}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True, help="e.g. jepa_context or jepa_query")
    ap.add_argument("--out-root", type=Path, default=JEPA_ROOT / "BTLA-embedding")
    ap.add_argument("--csls-root", type=Path, default=CSLS_MULTIOMICS)
    args = ap.parse_args()
    summary = run_track(args.model_slug, args.out_root, args.csls_root)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
