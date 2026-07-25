#!/usr/bin/env python
"""Build the ESM2 embedding archive consumed by exp3/exp4 training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from jepa_poc.data.esm_embeddings import build_esm2_embeddings
from jepa_poc.data.vocab import GeneVocab


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gene-vocab",
        type=Path,
        default=Path("data/processed/gene_vocab.tsv"),
    )
    parser.add_argument(
        "--sequence-table",
        type=Path,
        required=True,
        help="CSV with gene_symbol/gene_name and Sequence/sequence/protein_sequence columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/esm2_gene_embeddings.npz"),
    )
    parser.add_argument(
        "--model-name",
        default="facebook/esm2_t33_650M_UR50D",
    )
    parser.add_argument("--max-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    genes = GeneVocab.from_tsv(args.gene_vocab).genes
    embeddings, fallback_mask, manifest = build_esm2_embeddings(
        genes,
        args.sequence_table,
        model_name=args.model_name,
        max_len=args.max_len,
        batch_size=args.batch_size,
        device=args.device,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        embeddings=embeddings,
        fallback_mask=fallback_mask,
        genes=np.asarray(genes, dtype=object),
    )
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {args.output} and {manifest_path}")


if __name__ == "__main__":
    main()
