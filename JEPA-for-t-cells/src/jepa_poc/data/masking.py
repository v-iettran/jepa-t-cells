from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class MaskSample:
    """Context and target gene indices for one JEPA batch."""

    context_idx: np.ndarray
    target_blocks: list[np.ndarray]


def sample_masks(
    n_genes: int,
    ctx_frac: float,
    n_target_blocks: int,
    target_frac: float,
    rng: np.random.Generator | None = None,
) -> MaskSample:
    """Sample disjoint context genes and target gene blocks.

    The POC uses one mask sample per batch. This keeps tensor shapes static and
    makes the smoke tests deterministic while still exercising the JEPA objective.
    """

    if n_genes < 4:
        raise ValueError("n_genes must be at least 4")
    if not 0 < ctx_frac < 1:
        raise ValueError("ctx_frac must be in (0, 1)")
    if not 0 < target_frac < 1:
        raise ValueError("target_frac must be in (0, 1)")
    if n_target_blocks < 1:
        raise ValueError("n_target_blocks must be positive")

    rng = rng or np.random.default_rng()
    total_target = max(1, int(round(n_genes * target_frac)))
    context_size = max(1, int(round(n_genes * ctx_frac)))
    required = context_size + total_target * n_target_blocks
    if required > n_genes:
        scale = n_genes / required
        context_size = max(1, int(context_size * scale))
        total_target = max(1, int(total_target * scale))

    perm = rng.permutation(n_genes)
    cursor = 0
    context_idx = np.sort(perm[cursor : cursor + context_size])
    cursor += context_size
    target_blocks: list[np.ndarray] = []
    for _ in range(n_target_blocks):
        block = np.sort(perm[cursor : cursor + total_target])
        cursor += total_target
        target_blocks.append(block)

    return MaskSample(context_idx=context_idx, target_blocks=target_blocks)


def masks_to_torch(mask: MaskSample, device: torch.device | str | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Convert numpy mask indices to torch tensors."""

    context = torch.as_tensor(mask.context_idx, dtype=torch.long, device=device)
    targets = [torch.as_tensor(block, dtype=torch.long, device=device) for block in mask.target_blocks]
    return context, targets
