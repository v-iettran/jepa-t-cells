"""Build ESM2 embeddings for the PoC gene panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


def _load_sequences(seq_table: Path) -> dict[str, str]:
    df = pd.read_csv(seq_table)
    symbol_col = "gene_symbol" if "gene_symbol" in df.columns else "gene_name"
    seq_col = next((c for c in ["Sequence", "sequence", "protein_sequence"] if c in df.columns), None)
    if seq_col is None:
        raise ValueError(f"no sequence column found in {seq_table}; columns={list(df.columns)}")
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        gene = str(row[symbol_col])
        seq = row.get(seq_col, "")
        if isinstance(seq, str) and len(seq) > 0:
            out[gene] = seq
    return out


@torch.no_grad()
def build_esm2_embeddings(
    genes: list[str],
    seq_table: Path,
    *,
    model_name: str,
    max_len: int,
    batch_size: int,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (embeddings [G, d], fallback_mask [G], manifest dict)."""

    sequences = _load_sequences(seq_table)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    d_esm = int(model.config.hidden_size)
    emb = np.zeros((len(genes), d_esm), dtype=np.float32)
    fallback = np.zeros(len(genes), dtype=bool)
    fallback_genes: list[str] = []

    batch_genes: list[str] = []
    batch_seqs: list[str] = []
    for i, gene in enumerate(genes):
        seq = sequences.get(gene)
        if not seq:
            fallback[i] = True
            fallback_genes.append(gene)
            continue
        batch_genes.append(gene)
        batch_seqs.append(seq[:max_len])
        if len(batch_seqs) >= batch_size or i == len(genes) - 1:
            if batch_seqs:
                tokens = tokenizer(
                    batch_seqs,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                ).to(device)
                out = model(**tokens).last_hidden_state
                # mean over residues excluding special tokens
                mask = tokens["attention_mask"].unsqueeze(-1)
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                for j, gene_j in enumerate(batch_genes):
                    emb[genes.index(gene_j)] = pooled[j].cpu().numpy().astype(np.float32)
            batch_genes, batch_seqs = [], []

    manifest = {
        "esm_model": model_name,
        "d_esm": d_esm,
        "n_genes": len(genes),
        "n_fallback": int(fallback.sum()),
        "fallback_frac": float(fallback.mean()),
        "fallback_genes": fallback_genes,
        "seq_table": str(seq_table),
        "max_len": max_len,
        "pooling": "mean_over_residues_excluding_special_tokens",
    }
    return emb, fallback, manifest
