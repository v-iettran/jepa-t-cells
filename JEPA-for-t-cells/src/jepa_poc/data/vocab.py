from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import pandas as pd


@dataclass(frozen=True)
class GeneVocab:
    genes: list[str]

    @property
    def size(self) -> int:
        return len(self.genes)

    def index(self) -> dict[str, int]:
        return {gene: i for i, gene in enumerate(self.genes)}

    def to_tsv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"gene": self.genes, "idx": range(len(self.genes))}).to_csv(path, sep="\t", index=False)

    @classmethod
    def from_tsv(cls, path: str | Path) -> "GeneVocab":
        df = pd.read_csv(path, sep="\t")
        return cls(genes=df.sort_values("idx")["gene"].astype(str).tolist())


def _genes_from_adata(adata: ad.AnnData) -> set[str]:
    if "gene_symbol" in adata.var:
        return set(adata.var["gene_symbol"].astype(str))
    if "gene_name" in adata.var:
        return set(adata.var["gene_name"].astype(str))
    return set(map(str, adata.var_names))


def build_vocab(adata_paths: list[str | Path], max_genes: int | None = None) -> GeneVocab:
    """Build an intersected gene vocabulary from one or more AnnData files."""

    gene_sets: list[set[str]] = []
    for path in adata_paths:
        adata = ad.read_h5ad(path, backed="r")
        gene_sets.append(_genes_from_adata(adata))
        adata.file.close()
    if not gene_sets:
        raise ValueError("No AnnData paths provided")
    genes = sorted(set.intersection(*gene_sets))
    if max_genes is not None:
        genes = genes[:max_genes]
    return GeneVocab(genes=genes)
