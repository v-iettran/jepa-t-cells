"""Save the raw per-gene ESM2-identity embedding for an exp3/exp4 arm.

Saves ``encoder.gene_query(gene_idx)`` for all genes in the vocab -- the
frozen ESM2 vector projected through the trained ``id_proj``/``h_empty``/
``query_proj`` layers (see ``src/jepa_poc/models/gene_tokenizer.py``). This is
the raw [n_genes, d_model] matrix, with no UMAP/Leiden transform applied --
use ``scripts/esm_gene_umap.py`` for the projected/clustered view.

Usage:
    PYTHONPATH=src python scripts/save_gene_embeddings.py \
        --encoder runs/exp4_armA/ema_target_encoder.pt \
        --label exp4_armA \
        --out-dir runs/gene_embeddings
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from jepa_poc.config import load_config
from jepa_poc.models.gene_tokenizer import ESMGeneTokenEncoder

JEPA_ROOT = Path(__file__).resolve().parent.parent


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _build_encoder(cfg) -> ESMGeneTokenEncoder:
    esm = np.load(cfg.data.esm_embeddings_path, allow_pickle=True)
    return ESMGeneTokenEncoder(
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


def load_esm_encoder(cfg, encoder_path: Path) -> ESMGeneTokenEncoder:
    """Load a pre-extracted encoder state dict (e.g. ``ema_target_encoder.pt``)."""
    import torch

    encoder = _build_encoder(cfg)
    state = torch.load(encoder_path, map_location="cpu", weights_only=False)
    report = encoder.load_state_dict(state, strict=False)
    if report.missing_keys or report.unexpected_keys:
        _log(f"load_state_dict report: {report}")
    return encoder.eval()


def load_esm_encoder_from_checkpoint(cfg, checkpoint: Path, arm: str) -> ESMGeneTokenEncoder:
    """Load straight from a Lightning ``.ckpt`` (arm1 -> target_encoder, arm2 -> context_encoder)."""
    import torch

    encoder = _build_encoder(cfg)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    prefix = "model.target_encoder." if arm == "arm1" else "model.context_encoder."
    sub = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
    if not sub:
        alt = "model.context_encoder." if arm == "arm1" else "model.target_encoder."
        sub = {k.removeprefix(alt): v for k, v in state.items() if k.startswith(alt)}
    report = encoder.load_state_dict(sub, strict=False)
    _log(f"loaded {checkpoint} (step={ckpt.get('global_step', '?')}); load_report={report}")
    return encoder.eval()


def gene_query_embedding(encoder: ESMGeneTokenEncoder) -> np.ndarray:
    import torch

    with torch.no_grad():
        idx = torch.arange(encoder.n_genes)
        return encoder.gene_query(idx).float().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", type=Path, default=None,
                     help="Pre-extracted EMA/context encoder .pt state dict (e.g. ema_target_encoder.pt).")
    ap.add_argument("--checkpoint", type=Path, default=None,
                     help="Lightning .ckpt to load the encoder from directly (fallback if --encoder unavailable).")
    ap.add_argument("--arm", choices=["arm1", "arm2"], default=None,
                     help="Required with --checkpoint: arm1 -> target_encoder, arm2 -> context_encoder.")
    ap.add_argument("--label", required=True, help="Model name, e.g. exp4_armA / exp4_armB.")
    ap.add_argument("--config", type=Path, default=JEPA_ROOT / "configs/exp3.yaml")
    ap.add_argument("--esm-npz", type=Path, default=None,
                     help="Overrides cfg.data.esm_embeddings_path; used to source gene_names.")
    ap.add_argument("--out-dir", type=Path, default=JEPA_ROOT / "runs/gene_embeddings")
    ap.add_argument("--step", type=int, default=None, help="Training step this encoder was extracted at (for metadata).")
    args = ap.parse_args()
    if not args.encoder and not args.checkpoint:
        ap.error("one of --encoder or --checkpoint is required")
    if args.checkpoint and not args.arm:
        ap.error("--arm is required with --checkpoint")

    cfg = load_config(str(args.config))
    esm_path = args.esm_npz or Path(cfg.data.esm_embeddings_path)
    esm = np.load(esm_path, allow_pickle=True)
    gene_names = esm["genes"].astype(str)

    if args.encoder:
        _log(f"[{args.label}] loading encoder from {args.encoder}")
        encoder = load_esm_encoder(cfg, args.encoder)
        source = str(args.encoder)
    else:
        _log(f"[{args.label}] loading encoder from checkpoint {args.checkpoint} (arm={args.arm})")
        encoder = load_esm_encoder_from_checkpoint(cfg, args.checkpoint, args.arm)
        source = str(args.checkpoint)
    emb = gene_query_embedding(encoder)
    _log(f"[{args.label}] gene_query embedding: {emb.shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.out_dir / f"{args.label}_gene_query.npz"
    np.savez(out_npz, gene_names=gene_names, embedding=emb)
    _log(f"Wrote {out_npz}")

    meta = {
        "label": args.label,
        "encoder": source,
        "step": args.step,
        "embedding_shape": list(emb.shape),
        "embedding_kind": "gene_query",
        "description": (
            "Cell-agnostic per-gene predictor query: query_proj(concat[id_proj(esm_or_h_empty), "
            "fallback_indicator]). Frozen ESM2 identity + trained projection heads; no UMAP/clustering applied."
        ),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_meta = args.out_dir / f"{args.label}_gene_query.meta.json"
    out_meta.write_text(json.dumps(meta, indent=2))
    _log(f"Wrote {out_meta}")


if __name__ == "__main__":
    main()
