from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData


def make_synthetic_anndata(
    n_cells: int = 1024,
    n_genes: int = 500,
    n_labels: int = 5,
    n_batches: int = 4,
    n_perturbations: int = 6,
    seed: int = 13,
) -> AnnData:
    """Create a small AnnData with cluster and perturbation structure.

    Emits CZI CD4 Perturb-seq style obs columns (``10xrun_id``, ``donor_id``,
    ``culture_condition``, ``guide_type``, ``perturbed_gene_name``,
    ``low_quality``) alongside generic ``batch``/``donor``/``perturbation``
    columns so existing smoke tests and the new prep pipeline both work.
    """

    rng = np.random.default_rng(seed)
    labels = rng.integers(0, n_labels, size=n_cells)
    batches = rng.integers(0, n_batches, size=n_cells)
    donors = rng.integers(0, max(2, n_batches), size=n_cells)
    conditions = rng.choice(["Rest", "Stim8hr", "Stim48hr"], size=n_cells)
    perturbations = rng.integers(0, n_perturbations, size=n_cells)
    perturbation_names = np.array(["control"] + [f"PERT{i}" for i in range(1, n_perturbations)])
    perturbation_labels = perturbation_names[perturbations]
    perturbation_labels[: max(8, n_cells // 10)] = "control"
    guide_type = np.where(perturbation_labels == "control", "non-targeting", "targeting")
    guide_ids = np.array(
        [f"NT_{i}" if g == "non-targeting" else f"sg_{p}_{i}" for i, (g, p) in enumerate(zip(guide_type, perturbation_labels))]
    )

    label_programs = rng.gamma(shape=1.5, scale=1.0, size=(n_labels, n_genes)).astype(np.float32)
    batch_offsets = rng.normal(loc=0.0, scale=0.15, size=(n_batches, n_genes)).astype(np.float32)
    base = rng.gamma(shape=2.0, scale=1.0, size=n_genes).astype(np.float32)

    log_rate = np.log1p(base)[None, :] + 0.4 * label_programs[labels] + batch_offsets[batches]
    for p in range(1, n_perturbations):
        affected = slice((p * 17) % n_genes, min(n_genes, (p * 17) % n_genes + 24))
        mask = perturbation_labels == f"PERT{p}"
        log_rate[mask, affected] += 1.5
    rate = np.exp(np.clip(log_rate, -5.0, 5.0))
    counts = rng.poisson(rate).astype(np.float32)

    gene_names = [f"GENE{i}" for i in range(n_genes)]
    obs = pd.DataFrame(
        {
            "cell_type": [f"type_{x}" for x in labels],
            "annotation_group": [f"type_{x}" for x in labels],
            "batch": [f"batch_{x}" for x in batches],
            "donor": [f"donor_{x}" for x in donors],
            "perturbation": perturbation_labels,
            "10xrun_id": [f"R{x % 2 + 1}" for x in batches],
            "donor_id": [f"D{x}" for x in donors],
            "culture_condition": conditions,
            "guide_type": guide_type,
            "guide_id": guide_ids,
            "perturbed_gene_name": perturbation_labels,
            "low_quality": False,
            "split": "train",
        }
    )
    obs.index = [f"cell_{i}" for i in range(n_cells)]
    var = pd.DataFrame(index=gene_names)
    var["gene_symbol"] = gene_names
    var["gene_name"] = gene_names
    return AnnData(X=counts, obs=obs, var=var)
