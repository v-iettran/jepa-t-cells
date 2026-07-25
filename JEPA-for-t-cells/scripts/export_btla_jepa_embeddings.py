"""Export JEPA gene embeddings for the BTLA CSLS multi-omics pipeline.

Two versions:
  jepa_context  -- contextual per-gene vectors from running BTLA bulk RNA-seq
                   through the frozen exp4 Arm A encoder (expression-weighted
                   mean across 27 samples collapses gene_z to one row per gene).
  jepa_query    -- cell-agnostic gene_query() vectors (ESM2 identity + trained
                   projection heads; no BTLA expression context).

Writes CSLS-ready bundles under ``BTLA-embedding/data/<slug>/``:
  embeddings.npy, gene_ids.txt, meta.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

JEPA_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = JEPA_ROOT / "BTLA-embedding"
DEFAULT_BULK_NPZ = DEFAULT_OUT / "external_bulk/btla_bulk_armA/btla_bulk_armA_embeddings.npz"
DEFAULT_QUERY_NPZ = JEPA_ROOT / "runs/gene_embeddings/exp4_armA_gene_query.npz"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _write_bundle(out_dir: Path, genes: np.ndarray, emb: np.ndarray, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", emb.astype(np.float32))
    (out_dir / "gene_ids.txt").write_text("\n".join(genes.astype(str)) + "\n")
    meta["embedding_shape"] = list(emb.shape)
    meta["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    _log(f"Wrote {out_dir}/embeddings.npy {emb.shape} + gene_ids.txt")


def export_jepa_context(
    bulk_npz: Path,
    out_root: Path,
    collapse: str = "expr_weighted_mean",
    slug: str = "jepa_context",
    encoder_label: str = "exp4 Arm A",
) -> Path:
    """Collapse per-sample contextual gene_z to one vector per gene."""
    data = np.load(bulk_npz, allow_pickle=True)
    gene_names = data["gene_names"].astype(str)
    gene_z = data["gene_z"].astype(np.float32)  # (n_samples, n_genes, d_model)

    if collapse == "mean":
        emb = gene_z.mean(axis=0)
    elif collapse == "expr_weighted_mean":
        # Recompute log-CPM weights from the same bulk CSV used for embedding.
        import pandas as pd
        from jepa_poc.config import load_config
        from jepa_poc.data.loader import normalize_log_cpm

        report = json.loads((bulk_npz.parent / f"{bulk_npz.stem.replace('_embeddings', '')}_report.json").read_text())
        csv_path = Path(report["csv"])
        bulk = pd.read_csv(csv_path, index_col=0)
        cfg = load_config(str(JEPA_ROOT / "configs/exp3.yaml"))
        esm = np.load(cfg.data.esm_embeddings_path, allow_pickle=True)
        vocab = esm["genes"].astype(str)
        bulk_upper = {g.upper(): g for g in bulk.index.astype(str)}
        aligned = np.zeros((bulk.shape[1], len(vocab)), dtype=np.float32)
        for i, g in enumerate(vocab):
            src = bulk_upper.get(g.upper())
            if src is not None:
                aligned[:, i] = bulk.loc[src].to_numpy(dtype=np.float32)
        values = normalize_log_cpm(aligned)  # (n_samples, n_genes)
        weights = values.T  # (n_genes, n_samples)
        w_sum = weights.sum(axis=1, keepdims=True)
        w_sum = np.where(w_sum == 0, 1.0, w_sum)
        emb = (gene_z.transpose(1, 0, 2) * weights[..., None]).sum(axis=1) / w_sum
    else:
        raise ValueError(f"unknown collapse={collapse!r}")

    out_dir = out_root / f"data/{slug}"
    meta = {
        "model_slug": slug,
        "embedding_kind": "contextual_per_gene",
        "source_npz": str(bulk_npz),
        "collapse": collapse,
        "description": (
            f"Per-gene transformer output from BTLA bulk samples through {encoder_label} encoder, "
            "collapsed across 27 samples. Uses batch_mode=none (no technical-batch token)."
        ),
        "ood_note": (
            "Bulk OOD collapse ratio ~0.06 vs in-distribution single-cell controls; "
            "interpret biological rankings with caution."
        ),
    }
    _write_bundle(out_dir, gene_names, emb, meta)
    return out_dir


def export_jepa_query(query_npz: Path, out_root: Path, slug: str = "jepa_query") -> Path:
    data = np.load(query_npz, allow_pickle=True)
    genes = data["gene_names"].astype(str)
    emb = data["embedding"].astype(np.float32)
    out_dir = out_root / f"data/{slug}"
    meta = {
        "model_slug": slug,
        "embedding_kind": "gene_query",
        "source_npz": str(query_npz),
        "description": (
            "Cell-agnostic gene_query() vectors: query_proj(concat[id_proj(esm_or_h_empty), "
            "fallback_indicator]). Independent of BTLA expression context."
        ),
    }
    _write_bundle(out_dir, genes, emb, meta)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--bulk-npz", type=Path, default=DEFAULT_BULK_NPZ)
    ap.add_argument("--query-npz", type=Path, default=DEFAULT_QUERY_NPZ)
    ap.add_argument("--collapse", choices=["expr_weighted_mean", "mean"], default="expr_weighted_mean")
    ap.add_argument("--context-slug", default="jepa_context", help="Output slug under data/ for contextual track.")
    ap.add_argument("--query-slug", default="jepa_query", help="Output slug under data/ for gene_query track.")
    ap.add_argument("--encoder-label", default="exp4 Arm A", help="Human-readable encoder name for metadata.")
    ap.add_argument("--version", choices=["both", "context", "query"], default="both")
    args = ap.parse_args()

    if args.version in ("both", "context"):
        if not args.bulk_npz.exists():
            raise FileNotFoundError(
                f"missing contextual bulk embeddings at {args.bulk_npz}; "
                "run scripts/embed_external_bulk.py first"
            )
        export_jepa_context(
            args.bulk_npz, args.out_root, collapse=args.collapse,
            slug=args.context_slug, encoder_label=args.encoder_label,
        )

    if args.version in ("both", "query"):
        if not args.query_npz.exists():
            raise FileNotFoundError(
                f"missing gene_query embeddings at {args.query_npz}; "
                "run scripts/save_gene_embeddings.py first"
            )
        export_jepa_query(args.query_npz, args.out_root, slug=args.query_slug)

    _log("Done.")


if __name__ == "__main__":
    main()
