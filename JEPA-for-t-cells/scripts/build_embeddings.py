"""Build a standardized embedding cache for one model (benchmarking.md).

Reconstructed script: the original ``build_embeddings.py`` referenced in
``jepa_poc/eval/tasks.py``'s docstring was lost from this machine (no source,
no bytecode, no git history). This reimplementation is a thin driver over the
intact ``jepa_poc.eval.pools`` / ``jepa_poc.eval.embedders`` modules, which
already contain all the actual embedding logic (these were not lost) — only
the CLI glue is being rewritten here. Output schema matches the existing
caches under ``runs/benchmark/<model>/embeddings.npz`` exactly, so it plugs
straight into ``scripts/score_benchmark.py``.

Usage (Arm 2 / SIGReg, checkpoint-only, no separate EMA-extracted encoder):
    PYTHONPATH=src python scripts/build_embeddings.py \
        --config configs/exp3.yaml --arm arm2 \
        --checkpoint runs/exp4_armB/checkpoints/step=85000.ckpt \
        --label exp4_armB --out-dir runs/benchmark/exp4_armB
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from jepa_poc.config import ensure_dir, load_config
from jepa_poc.eval.embedders import Embedder, JepaEsmEmbedder, JepaOrigEmbedder
from jepa_poc.eval.pools import CellPool, EvalPools, load_eval_pools


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _build_embedder(args, cfg, n_batches: int) -> Embedder:
    if args.arm == "exp1":
        return JepaOrigEmbedder(
            cfg, n_batches,
            encoder_path=Path(args.encoder) if args.encoder else None,
            checkpoint=Path(args.checkpoint) if args.checkpoint else None,
            device=args.device, batch_size=args.batch_size, label=args.label,
            batch_mode=args.batch_mode,
        )
    esm = np.load(cfg.data.esm_embeddings_path, allow_pickle=True)
    return JepaEsmEmbedder(
        cfg, n_batches, arm=args.arm, esm_table=esm["embeddings"], fallback_mask=esm["fallback_mask"],
        encoder_path=Path(args.encoder) if args.encoder else None,
        checkpoint=Path(args.checkpoint) if args.checkpoint else None,
        device=args.device, batch_size=args.batch_size, label=args.label,
        batch_mode=args.batch_mode,
    )


def _pool_to_dict(pool: CellPool, prefix: str, z: np.ndarray) -> dict:
    return {
        f"{prefix}_z": z,
        f"{prefix}_expr": pool.values,
        f"{prefix}_cond": pool.cond,
        **({f"{prefix}_gene": pool.gene} if prefix != "control" else {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp3.yaml")
    ap.add_argument("--arm", required=True, choices=["exp1", "arm1", "arm2"])
    ap.add_argument("--checkpoint", default=None, help="Lightning .ckpt to load the encoder from.")
    ap.add_argument("--encoder", default=None, help="Pre-extracted encoder .pt (overrides --checkpoint).")
    ap.add_argument("--label", required=True, help="Model name used as the cache key / output dir.")
    ap.add_argument("--out-dir", default=None, help="Defaults to runs/benchmark/<label>.")
    ap.add_argument("--n-control", type=int, default=150_000)
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--train-sampling", choices=["flat", "per_pert_hvg"], default="flat")
    ap.add_argument("--per-pert-cap", type=int, default=200)
    ap.add_argument("--batch-mode", choices=["trained", "none"], default="trained",
                    help="Inference batch token: trained=use cell batch id, none=drop batch token.")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(Path(args.out_dir or f"runs/benchmark/{args.label}"))

    _log(f"Loading shared eval pools (n_control={args.n_control:,}, n_train={args.n_train:,}, "
         f"train_sampling={args.train_sampling})")
    pools: EvalPools = load_eval_pools(
        cfg,
        n_control=args.n_control,
        n_train=args.n_train,
        train_sampling=args.train_sampling,
        per_pert_cap=args.per_pert_cap,
        seed=args.seed,
    )
    _log(
        f"control={pools.control.n:,}  train={pools.train.n:,}  test={pools.test.n:,}  "
        f"n_batches={pools.n_batches}  n_genes={pools.n_genes}"
    )

    embedder = _build_embedder(args, cfg, pools.n_batches)

    _log("Embedding control / train / test pools")
    control_z = embedder.embed(pools.control)
    train_z = embedder.embed(pools.train)
    test_z = embedder.embed(pools.test)
    _log(
        f"latent_dim={embedder.latent_dim}  control_z={control_z.shape}  "
        f"train_z={train_z.shape}  test_z={test_z.shape}"
    )

    cache = {
        "model": args.label,
        "latent_dim": embedder.latent_dim,
        "gene_names": np.array(pools.gene_names, dtype=object),
        **_pool_to_dict(pools.control, "control", control_z),
        **_pool_to_dict(pools.train, "train", train_z),
        **_pool_to_dict(pools.test, "test", test_z),
    }
    out_npz = out_dir / ("embeddings_none.npz" if args.batch_mode == "none" else "embeddings.npz")
    np.savez(out_npz, **cache)
    _log(f"Wrote {out_npz}")

    meta = {
        "model": args.label,
        "config": args.config,
        "latent_dim": int(embedder.latent_dim),
        "n_control": int(pools.control.n),
        "n_train": int(pools.train.n),
        "n_test": int(pools.test.n),
        "train_sampling": args.train_sampling,
        "per_pert_cap": int(args.per_pert_cap) if args.train_sampling == "per_pert_hvg" else None,
        "batch_mode": args.batch_mode,
        "checkpoint": args.checkpoint,
        "encoder": args.encoder,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_meta = out_dir / "embeddings.meta.json"
    out_meta.write_text(json.dumps(meta, indent=2))
    _log(f"Wrote {out_meta}")


if __name__ == "__main__":
    main()
