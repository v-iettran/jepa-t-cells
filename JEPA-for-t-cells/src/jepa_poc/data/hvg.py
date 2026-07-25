from __future__ import annotations

import scanpy as sc
from anndata import AnnData


def select_hvgs(adata: AnnData, n_top_genes: int = 2000, batch_key: str | None = None) -> list[str]:
    """Return a batch-aware HVG list without mutating the caller's AnnData.

    Prefers ``seurat_v3`` (which expects RAW counts) and falls back to ``seurat``
    on log-normalized counts when scikit-misc is unavailable.
    """

    work = adata.copy()
    kwargs: dict = {"n_top_genes": n_top_genes, "flavor": "seurat_v3"}
    if batch_key and batch_key in work.obs:
        kwargs["batch_key"] = batch_key
    try:
        sc.pp.highly_variable_genes(work, **kwargs)
    except (ImportError, ValueError):
        # seurat_v3 needs scikit-misc (ImportError) or raw counts (ValueError on
        # already-normalized data). Any other exception is a real bug and should
        # propagate instead of silently falling back.
        sc.pp.normalize_total(work, target_sum=1e4)
        sc.pp.log1p(work)
        kwargs["flavor"] = "seurat"
        sc.pp.highly_variable_genes(work, **kwargs)
    genes = work.var_names[work.var["highly_variable"]].astype(str).tolist()
    return genes[:n_top_genes]
