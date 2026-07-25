"""Embed an external bulk RNA-seq matrix through a frozen exp3/exp4 JEPA encoder.

This is an out-of-distribution use of the model: it was trained exclusively on
single-cell CD4+ T-cell Perturb-seq counts (see ``documents/
ood_compression_diagnostic.md``, which found the ESM2-tokenized arms compress
even same-modality external single-cell data ~20x more than PCA). Bulk
profiles are a bigger shift still (no per-cell sparsity/noise, aggregate
signal), so this script always runs the OOD collapse check (Analysis 1/5 of
that doc, applied to bulk vs the in-distribution control pool) alongside the
embedding extraction -- treat a collapsed result as untrustworthy, not as a
biological finding.

Produces, per sample:
  * ``cls_z``  [n_samples, d_model]        -- the pooled CLS/sample embedding.
  * ``gene_z`` [n_samples, n_genes, d_model] -- the contextual per-gene token
    output (``context_tokens[:, 1:, :]``), i.e. what changes with YOUR data
    (as opposed to ``gene_query()``, which is fixed regardless of input).

Usage:
    PYTHONPATH=src python scripts/embed_external_bulk.py \
        --csv ../BulkFormer/data/original_processed_data/BTLA_norm.csv \
        --label btla_bulk --encoder runs/exp4_armA/ema_target_encoder.pt
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from jepa_poc.config import load_config
from jepa_poc.data.loader import normalize_log_cpm
from jepa_poc.models.gene_tokenizer import ESMGeneTokenEncoder

JEPA_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_RE = re.compile(r"^(?P<prefix>[^_]+)_(?P<group>[A-Za-z]+)_(?P<time>\d+h)_r(?P<rep>\d+)$")
GROUP_COLORS = {"uc": "#4C78A8", "Tcr": "#F58518", "TcrBtla": "#54A24B"}
TIME_MARKERS = {"1h": "o", "4h": "s", "24h": "^"}


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_sample_names(columns: list[str]) -> pd.DataFrame:
    rows = []
    for c in columns:
        m = SAMPLE_RE.match(c)
        if not m:
            raise ValueError(f"sample name {c!r} does not match expected '<prefix>_<group>_<time>h_r<rep>' pattern")
        rows.append({"sample": c, "group": m["group"], "timepoint": m["time"], "replicate": f"r{m['rep']}"})
    return pd.DataFrame(rows)


def align_to_vocab(bulk: pd.DataFrame, vocab_genes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """bulk: [genes, samples] -> aligned [samples, len(vocab_genes)] + present mask."""
    bulk_upper = {g.upper(): g for g in bulk.index.astype(str)}
    n_samples = bulk.shape[1]
    aligned = np.zeros((n_samples, len(vocab_genes)), dtype=np.float32)
    present = np.zeros(len(vocab_genes), dtype=bool)
    for i, gene in enumerate(vocab_genes):
        src = bulk_upper.get(str(gene).upper())
        if src is not None:
            aligned[:, i] = bulk.loc[src].to_numpy(dtype=np.float32)
            present[i] = True
    return aligned, present


def load_encoder(cfg, encoder_path: Path) -> ESMGeneTokenEncoder:
    esm = np.load(cfg.data.esm_embeddings_path, allow_pickle=True)
    encoder = ESMGeneTokenEncoder(
        esm_embeddings=esm["embeddings"],
        fallback_mask=esm["fallback_mask"],
        n_batches=2,
        d_model=int(cfg.model.d_model),
        d_id_proj=int(cfg.model.d_id_proj),
        d_expr=int(cfg.model.d_expr),
        use_fallback_indicator=bool(cfg.model.use_fallback_indicator),
        n_layers=int(cfg.model.n_layers),
        n_heads=int(cfg.model.n_heads),
        dropout=float(cfg.model.dropout),
    )
    state = torch.load(encoder_path, map_location="cpu", weights_only=False)
    report = encoder.load_state_dict(state, strict=False)
    if report.missing_keys or report.unexpected_keys:
        _log(f"load_state_dict report: {report}")
    return encoder.eval()


@torch.no_grad()
def embed_full(encoder: ESMGeneTokenEncoder, values: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    encoder.to(device)
    v = torch.as_tensor(values, dtype=torch.float32, device=device)
    out = encoder(v, None)  # batch_mode=none: no technical-batch token for unseen external data
    out = out.float().cpu().numpy()
    return out[:, 0, :], out[:, 1:, :]


def pairwise_scale(z: np.ndarray, rng: np.random.Generator, max_n: int = 2000) -> float:
    """Mean pairwise Euclidean distance -- the ood_compression_diagnostic.md 'cell-to-cell scale'."""
    if z.shape[0] > max_n:
        idx = rng.choice(z.shape[0], size=max_n, replace=False)
        z = z[idx]
    d = np.linalg.norm(z[:, None, :] - z[None, :, :], axis=-1)
    iu = np.triu_indices(z.shape[0], k=1)
    return float(d[iu].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="genes x samples CSV, already-normalized bulk counts.")
    ap.add_argument("--label", required=True)
    ap.add_argument("--config", type=Path, default=JEPA_ROOT / "configs/exp3.yaml")
    ap.add_argument("--encoder", type=Path, default=JEPA_ROOT / "runs/exp4_armA/ema_target_encoder.pt")
    ap.add_argument("--reference-embeddings", type=Path,
                     default=JEPA_ROOT / "runs/benchmark/exp4_armA/embeddings_none.npz",
                     help="In-distribution cache; its control_z is the OOD-collapse reference scale.")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    out_dir = args.out_dir or (JEPA_ROOT / "runs/external_bulk" / args.label)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    _log(f"Loading {args.csv}")
    bulk = pd.read_csv(args.csv, index_col=0)
    meta = parse_sample_names(list(bulk.columns))
    _log(f"{bulk.shape[0]:,} genes x {bulk.shape[1]} samples | "
         f"groups={sorted(meta['group'].unique())} timepoints={sorted(meta['timepoint'].unique())}")

    cfg = load_config(str(args.config))
    esm = np.load(cfg.data.esm_embeddings_path, allow_pickle=True)
    vocab_genes = esm["genes"].astype(str)

    aligned, present = align_to_vocab(bulk, vocab_genes)
    _log(f"Vocab coverage: {present.sum()}/{len(vocab_genes)} genes present in bulk data "
         f"({present.mean():.1%}); {(~present).sum()} zero-filled")

    # Same recipe as jepa_poc.eval.pools._make_pool: normalize AFTER subsetting to the vocab,
    # so totals are computed over the same 2000 columns the model was trained against.
    values = normalize_log_cpm(aligned)

    _log(f"[{args.label}] loading encoder from {args.encoder}")
    encoder = load_encoder(cfg, args.encoder)
    cls_z, gene_z = embed_full(encoder, values, args.device)
    _log(f"[{args.label}] cls_z={cls_z.shape} gene_z={gene_z.shape}")

    out_npz = out_dir / f"{args.label}_embeddings.npz"
    np.savez(
        out_npz,
        sample=meta["sample"].to_numpy(),
        group=meta["group"].to_numpy(),
        timepoint=meta["timepoint"].to_numpy(),
        replicate=meta["replicate"].to_numpy(),
        gene_names=vocab_genes,
        gene_present=present,
        cls_z=cls_z,
        gene_z=gene_z,
    )
    _log(f"Wrote {out_npz}")

    # --- OOD collapse check (ood_compression_diagnostic.md Analysis 1/5, applied to bulk) ---
    bulk_scale = pairwise_scale(cls_z, rng)
    ref_scale = None
    if args.reference_embeddings.exists():
        ref = np.load(args.reference_embeddings, allow_pickle=True)
        ref_scale = pairwise_scale(ref["control_z"], rng)
    ratio = (bulk_scale / ref_scale) if ref_scale else None
    _log(f"cell-to-cell scale: bulk={bulk_scale:.3f} ref(in-dist control)={ref_scale} ratio={ratio}")

    # --- quick sanity-check scatter: PCA of the sample-level CLS embeddings ---
    z_c = cls_z - cls_z.mean(axis=0, keepdims=True)
    u, s, vt = np.linalg.svd(z_c, full_matrices=False)
    pc = u[:, :2] * s[:2]
    fig, ax = plt.subplots(figsize=(6, 5))
    for g, color in GROUP_COLORS.items():
        for t, marker in TIME_MARKERS.items():
            m = (meta["group"] == g).to_numpy() & (meta["timepoint"] == t).to_numpy()
            if m.sum() == 0:
                continue
            ax.scatter(pc[m, 0], pc[m, 1], c=color, marker=marker, s=70, edgecolors="black",
                       linewidths=0.5, label=f"{g} {t}")
    ax.set_xlabel("PC1 (of CLS embedding)")
    ax.set_ylabel("PC2 (of CLS embedding)")
    ax.set_title(f"{args.label}: JEPA CLS embedding, {cls_z.shape[0]} bulk samples")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig_path = out_dir / f"{args.label}_cls_pca.png"
    fig.savefig(fig_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    _log(f"Wrote {fig_path}")

    report = {
        "label": args.label,
        "csv": str(args.csv),
        "encoder": str(args.encoder),
        "n_samples": int(bulk.shape[1]),
        "n_genes_source": int(bulk.shape[0]),
        "vocab_size": int(len(vocab_genes)),
        "vocab_coverage": float(present.mean()),
        "vocab_present": int(present.sum()),
        "vocab_missing": int((~present).sum()),
        "ood_check": {
            "bulk_cell_to_cell_scale": bulk_scale,
            "reference_cell_to_cell_scale": ref_scale,
            "ratio_bulk_over_reference": ratio,
            "interpretation": (
                "ratio << 1 means the bulk embeddings occupy a much smaller region than "
                "in-distribution single-cell embeddings -- the collapse pattern documented in "
                "ood_compression_diagnostic.md for external data. Treat downstream biology with "
                "skepticism if ratio is far below 1 (that doc's Arce case: ~0.04-0.05, i.e. ~20x)."
            ),
        },
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_meta = out_dir / f"{args.label}_report.json"
    out_meta.write_text(json.dumps(report, indent=2))
    _log(f"Wrote {out_meta}")
    _log(json.dumps(report["ood_check"], indent=2))


if __name__ == "__main__":
    main()
