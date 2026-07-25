"""08f-style CRISPRi confirmation for a JEPA CSLS top-25 track.

Reads ``btla_tf_<model>_top25.csv`` and the model embedding bundle, recomputes
CSLS seed-target predictions per TF, and tests overlap with CD4 CRISPRi DE genes
(Stim8hr, adj_p < 0.05) from ``GWCD4i.DE_stats.h5ad``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from btla_csls_track import (
    CSLS_K,
    CSLS_MULTIOMICS,
    TOPN_NEIGHBOURS,
    _log,
    compute_csls_matrix,
    cosine_similarity_matrix,
    load_symbol_embeddings,
)

JEPA_ROOT = Path(__file__).resolve().parent.parent
VALIDATION_COND = "Stim8hr"
DE_PADJ_THRESHOLD = 0.05


def hypergeom_enrichment(k: int, n: int, K: int, M: int) -> tuple[float, float]:
    if n <= 0 or K <= 0 or k <= 0:
        return float("nan"), float("nan")
    p = float(hypergeom.sf(k - 1, M, K, n))
    a, b, c, d = k, n - k, K - k, M - K - (n - k)
    or_val = float("inf") if min(a, b, c, d) <= 0 else (a / b) / (c / d)
    return p, or_val


def csls_seed_targets_by_tf(genes: list[str], S: np.ndarray, seed_panel: set[str], tfs: list[str], topn: int = TOPN_NEIGHBOURS) -> dict[str, set[str]]:
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    seed_in = seed_panel & set(genes)
    G = len(genes)
    out: dict[str, set[str]] = {}
    for tf in tfs:
        if tf not in gene_to_idx:
            out[tf] = set()
            continue
        i = gene_to_idx[tf]
        nn = np.argpartition(-S[i], min(topn, G - 1))[:topn]
        out[tf] = {genes[j] for j in nn} & seed_in
    return out


def load_arm_matrices(de_stats_h5ad: Path, condition: str, tfs: list[str]):
    de = ad.read_h5ad(de_stats_h5ad, backed="r")
    de_obs = de.obs.reset_index(drop=True)
    arm_mask = (
        (de_obs["culture_condition"].astype(str) == condition)
        & (de_obs["target_contrast_gene_name"].astype(str).isin(tfs))
    )
    row_idx = np.where(arm_mask.values)[0]
    order = np.argsort(row_idx)
    sorted_idx = row_idx[order]
    inv_order = np.argsort(order)
    with h5py.File(de_stats_h5ad, "r") as f:
        adjp_mat = f["layers/adj_p_value"][sorted_idx, :][inv_order]
    arm_tf = de_obs.loc[row_idx, "target_contrast_gene_name"].astype(str).values
    arm_cells = de_obs.loc[row_idx, "n_cells_target"].values
    arm_otsig = de_obs.loc[row_idx, "ontarget_significant"].values
    tf_to_pos = {tf: pos for pos, tf in enumerate(arm_tf)}
    de_gene_names = de.var["gene_name"].astype(str).values
    return adjp_mat, tf_to_pos, arm_cells, arm_otsig, de_gene_names


def run_crispri(model_slug: str, out_root: Path, csls_root: Path = CSLS_MULTIOMICS) -> Path:
    results_dir = out_root / "results" / model_slug
    data_dir = out_root / "data" / model_slug
    top25_path = results_dir / f"btla_tf_{model_slug}_top25.csv"
    if not top25_path.exists():
        raise FileNotFoundError(f"missing top-25 CSV: {top25_path}")

    deg_table = pd.read_csv(csls_root / "results/btla_csls_multiomics/btla_4h_deg_gene_level_table.csv")
    seed_genes = set(deg_table.loc[deg_table["contrast_id"] == "BTLA_TCR_vs_TCR", "gene"])

    top25 = pd.read_csv(top25_path)
    tfs = top25["gene"].astype(str).tolist()
    rank_col = f"{model_slug}_csls_rank"

    genes, X = load_symbol_embeddings(data_dir / "embeddings.npy", data_dir / "gene_ids.txt")
    S = compute_csls_matrix(cosine_similarity_matrix(X), k=CSLS_K)
    by_tf = csls_seed_targets_by_tf(genes, S, seed_genes, tfs)

    de_stats = csls_root / "data/raw/cd4_perturb/GWCD4i.DE_stats.h5ad"
    adjp_8hr, tf_to_pos, arm_cells, arm_otsig, de_gene_names = load_arm_matrices(de_stats, VALIDATION_COND, tfs)
    n_measured = len(de_gene_names)
    _log(f"[{model_slug}] CRISPRi measured genes={n_measured:,}; Stim8hr arms={len(tf_to_pos)}/{len(tfs)}")

    rows = []
    for _, urow in top25.iterrows():
        tf = str(urow["gene"])
        pred = by_tf.get(tf, set())
        row = {
            "TF": tf,
            "primary_track": f"JEPA {model_slug}",
            rank_col: urow.get(rank_col),
            "is_BTLA_vs_TCR_seed": bool(urow.get("is_BTLA_vs_TCR_seed", False)),
            "BTLA_vs_TCR_direction": urow.get("BTLA_vs_TCR_direction", "not_seed"),
            f"{model_slug}_n_predicted": len(pred),
        }
        if tf not in tf_to_pos:
            row.update({
                "crispri_arm_present": False,
                "primary_n_predicted": len(pred),
                "primary_n_confirmed": np.nan,
                "primary_frac_confirmed": np.nan,
                "primary_hypergeom_p": np.nan,
            })
            rows.append(row)
            continue
        pos = tf_to_pos[tf]
        padj_k = adjp_8hr[pos, :]
        de_hit = np.isfinite(padj_k) & (padj_k < DE_PADJ_THRESHOLD)
        de8 = set(de_gene_names[de_hit])
        conf = pred & de8
        k = len(conf)
        hp, _ = hypergeom_enrichment(k, len(pred), int(de_hit.sum()), n_measured) if pred else (np.nan, np.nan)
        row.update({
            "crispri_arm_present": True,
            "ontarget_kd_significant": bool(arm_otsig[pos]),
            "n_cells_target": int(arm_cells[pos]) if not pd.isna(arm_cells[pos]) else np.nan,
            "n_de_genes_crispri": int(de_hit.sum()),
            "primary_n_predicted": len(pred),
            "primary_n_confirmed": k,
            "primary_frac_confirmed": (k / len(pred)) if pred else np.nan,
            "primary_hypergeom_p": hp,
            "primary_targets_confirmed": "|".join(sorted(conf)) if conf else "",
        })
        rows.append(row)

    out = pd.DataFrame(rows)
    out_path = results_dir / f"nb08f_{model_slug}_csls_top25_crispri_confirmation.csv"
    out.to_csv(out_path, index=False)
    scorable = out[out["crispri_arm_present"] == True]
    _log(f"[{model_slug}] wrote {out_path} ({len(out)} rows); scorable arms={len(scorable)}")
    if len(scorable):
        _log(f"[{model_slug}] mean primary_frac_confirmed={scorable['primary_frac_confirmed'].mean():.3f}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-slug", required=True)
    ap.add_argument("--out-root", type=Path, default=JEPA_ROOT / "BTLA-embedding")
    ap.add_argument("--csls-root", type=Path, default=CSLS_MULTIOMICS)
    args = ap.parse_args()
    run_crispri(args.model_slug, args.out_root, args.csls_root)


if __name__ == "__main__":
    main()
