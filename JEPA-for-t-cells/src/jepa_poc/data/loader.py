from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.utils.data import DataLoader, Dataset, Sampler

from jepa_poc.data.vocab import GeneVocab


class BalancedBatchSampler(Sampler):
    """Yield minibatches with an EQUAL number of cells from each technical-batch group.

    Required by the within-batch regularizer round: the per-group anti-collapse
    term (esp. SIGReg's Epps-Pulley estimate) needs an adequate, fixed sample from
    every batch group every step. With ``batch_size`` divisible by the number of
    groups, each step draws exactly ``batch_size // n_groups`` cells per group
    (e.g. 512 -> 256 from each of the 2 CZI runs), guaranteeing the >=256/group
    floor regardless of the random draw.

    Each epoch reshuffles within every group; epoch length is bounded by the
    smallest group so no group is exhausted (larger groups are subsampled and
    reshuffled across epochs).
    """

    def __init__(self, batch_ids: np.ndarray, batch_size: int, *, seed: int = 0,
                 drop_last: bool = True) -> None:
        self.batch_ids = np.asarray(batch_ids)
        self.groups = np.unique(self.batch_ids)
        self.n_groups = int(len(self.groups))
        if batch_size % self.n_groups != 0:
            raise ValueError(f"batch_size ({batch_size}) must be divisible by n_groups ({self.n_groups})")
        self.batch_size = int(batch_size)
        self.per_group = batch_size // self.n_groups
        self.group_idx = {int(g): np.where(self.batch_ids == g)[0] for g in self.groups}
        self.seed = int(seed)
        self.epoch = 0
        self._batches_per_epoch = min(len(idx) // self.per_group for idx in self.group_idx.values())
        if self._batches_per_epoch == 0:
            raise ValueError(f"a batch group has fewer than per_group={self.per_group} cells")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self._batches_per_epoch

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        perms = {g: rng.permutation(idx) for g, idx in self.group_idx.items()}
        for b in range(self._batches_per_epoch):
            batch: list[int] = []
            s = b * self.per_group
            for g in self.group_idx:
                batch.extend(int(i) for i in perms[g][s : s + self.per_group])
            rng.shuffle(batch)
            yield batch


def _to_dense_float32(x: Any) -> np.ndarray:
    if sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def normalize_log_cpm(x: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    totals = x.sum(axis=1, keepdims=True)
    totals[totals == 0] = 1.0
    return np.log1p((x / totals) * target_sum).astype(np.float32)


def read_and_align_anndata(path: str | Path, vocab: GeneVocab | None = None) -> ad.AnnData:
    """Load AnnData and align columns to the provided vocabulary.

    Missing genes are filled with zeros so the model can use one fixed gene index
    across TCellAtlas and Perturb-seq.
    """

    adata = ad.read_h5ad(path)
    if vocab is None:
        return adata
    if "gene_symbol" in adata.var:
        gene_names = adata.var["gene_symbol"].astype(str).tolist()
    elif "gene_name" in adata.var:
        gene_names = adata.var["gene_name"].astype(str).tolist()
    else:
        gene_names = list(map(str, adata.var_names))
    gene_to_col = {gene: i for i, gene in enumerate(gene_names)}
    aligned = np.zeros((adata.n_obs, vocab.size), dtype=np.float32)
    present_genes: list[str] = []
    present_cols: list[int] = []
    target_cols: list[int] = []
    for target_col, gene in enumerate(vocab.genes):
        source_col = gene_to_col.get(gene)
        if source_col is not None:
            present_genes.append(gene)
            present_cols.append(source_col)
            target_cols.append(target_col)
    if present_cols:
        aligned[:, target_cols] = _to_dense_float32(adata.X[:, present_cols])
    obs = adata.obs.copy()
    var = pd.DataFrame(index=vocab.genes)
    var["gene_symbol"] = vocab.genes
    out = ad.AnnData(X=aligned, obs=obs, var=var)
    out.uns["present_genes"] = present_genes
    return out


@dataclass
class Encoders:
    batch_to_id: dict[str, int]
    label_to_id: dict[str, int]
    perturbation_to_id: dict[str, int]


def fit_encoders(
    obs: pd.DataFrame,
    batch_key: str = "batch",
    label_key: str = "annotation_group",
    perturbation_key: str = "perturbation",
) -> Encoders:
    def make_map(key: str) -> dict[str, int]:
        if key not in obs:
            return {"unknown": 0}
        series = pd.Series(obs[key])
        if isinstance(series.dtype, pd.CategoricalDtype):
            series = series.astype(object)
        values = sorted(series.fillna("unknown").astype(str).unique())
        return {value: i for i, value in enumerate(values)}

    return Encoders(
        batch_to_id=make_map(batch_key),
        label_to_id=make_map(label_key),
        perturbation_to_id=make_map(perturbation_key),
    )


class TCellDataset(Dataset[dict[str, torch.Tensor]]):
    """Tensor dataset for JEPA pretraining and downstream evaluation.

    Keeps the underlying matrix sparse when possible and normalizes one row at a
    time inside ``__getitem__``. This makes large pretrain datasets (millions of
    cells) fit on a single 256 GB host even with multiple DataLoader workers.
    """

    def __init__(
        self,
        adata: ad.AnnData,
        encoders: Encoders | None = None,
        split: str | None = None,
        batch_key: str = "batch",
        label_key: str = "annotation_group",
        perturbation_key: str = "perturbation",
        split_key: str = "split",
        normalize: bool = True,
    ) -> None:
        if split and split_key in adata.obs:
            adata = adata[adata.obs[split_key].astype(str) == split].copy()
        self.adata = adata
        self.normalize = normalize

        X = adata.X
        if sparse.issparse(X):
            self._X_sparse = X.tocsr().astype(np.float32, copy=False)
            self._X_dense: np.ndarray | None = None
            self._n_rows = int(self._X_sparse.shape[0])
        else:
            self._X_sparse = None
            self._X_dense = np.asarray(X, dtype=np.float32)
            self._n_rows = int(self._X_dense.shape[0])

        self.encoders = encoders or fit_encoders(adata.obs, batch_key, label_key, perturbation_key)
        self.batch_key = batch_key
        self.label_key = label_key
        self.perturbation_key = perturbation_key

        self.batch_ids = self._encode(batch_key, self.encoders.batch_to_id)
        self.label_ids = self._encode(label_key, self.encoders.label_to_id)
        self.perturbation_ids = self._encode(perturbation_key, self.encoders.perturbation_to_id)

    def _encode(self, key: str, mapping: dict[str, int]) -> np.ndarray:
        if key not in self.adata.obs:
            return np.zeros(self.adata.n_obs, dtype=np.int64)
        series = self.adata.obs[key]
        if isinstance(series.dtype, pd.CategoricalDtype):
            series = series.astype(object)
        return (
            series.fillna("unknown")
            .astype(str)
            .map(lambda x: mapping.get(x, 0))
            .to_numpy(dtype=np.int64)
        )

    def _row(self, idx: int) -> np.ndarray:
        if self._X_sparse is not None:
            row = np.asarray(self._X_sparse[idx].todense(), dtype=np.float32).reshape(-1)
        else:
            row = self._X_dense[idx]
        if self.normalize:
            total = float(row.sum())
            if total > 0.0:
                row = np.log1p(row / total * 1e4).astype(np.float32, copy=False)
        return row

    @property
    def values(self) -> np.ndarray:
        """Materialize the full normalized matrix as a dense ``float32`` array.

        Used by downstream evaluation scripts that need ground-truth expression
        per cell. Avoid touching this on the pretrain dataset (memory blow-up).
        """

        if self._X_dense is not None:
            arr = self._X_dense
        else:
            arr = np.asarray(self._X_sparse.toarray(), dtype=np.float32)
        return normalize_log_cpm(arr) if self.normalize else arr

    def __len__(self) -> int:
        return self._n_rows

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "values": torch.from_numpy(self._row(idx)),
            "batch_id": torch.tensor(self.batch_ids[idx], dtype=torch.long),
            "label": torch.tensor(self.label_ids[idx], dtype=torch.long),
            "perturbation": torch.tensor(self.perturbation_ids[idx], dtype=torch.long),
            "index": torch.tensor(idx, dtype=torch.long),
        }


def make_dataloader(
    dataset: Dataset[dict[str, torch.Tensor]],
    batch_size: int = 512,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader[dict[str, torch.Tensor]]:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=torch.cuda.is_available())
