"""Experiment 3 JEPA models: new ESM2 tokenization + reconstruction.

Two arms share everything except the target view and the collapse-prevention
term (the only intended differences from A0):

* ``JEPAArm1`` — A0's stabilization kept: EMA teacher / student, VICReg variance
  floor on the CLS embedding, stop-gradient on the teacher target. Adds a
  per-gene reconstruction term.
* ``JEPAArm2`` — EMA/teacher removed: a single symmetric encoder processes both
  views with gradients flowing through both (no stop-gradient); SIGReg (LeJEPA
  Epps-Pulley slicing test) is the sole anti-collapse term. Same reconstruction.

Both reconstruct the masked-gene scalar expression from the predictor's per-gene
output (the student's per-gene latent for masked genes), so the reconstruction
input and weight ``lambda_rec`` are identical across arms.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from jepa_poc.data.masking import masks_to_torch, sample_masks
from jepa_poc.models.gene_tokenizer import ESMGeneTokenEncoder
from jepa_poc.models.predictor import JEPAPredictor


@dataclass
class ReconLossOutput:
    loss: torch.Tensor
    prediction_loss: torch.Tensor
    recon_loss: torch.Tensor
    stabilization_loss: torch.Tensor  # VICReg (Arm 1) or SIGReg (Arm 2)
    target_std: torch.Tensor


def _within_batch_average(cls, batch_id, term_fn, min_group: int = 2):
    """Compute an anti-collapse term *per technical-batch group, then average*.

    This replaces the global anti-collapse computation so the regularizer can no
    longer be satisfied by separating the batch anchors — it must spread cells
    *within* each batch group (the biology). Critically there is NO global
    statistic and NO global centering: ``term_fn`` sees one group's embeddings
    only and does any centering/normalization it needs on that group alone.

    Groups with fewer than ``min_group`` cells are skipped (only relevant to
    unbalanced validation batches; the training sampler guarantees >=256/group).
    """
    if batch_id is None:
        return term_fn(cls)
    groups = torch.unique(batch_id)
    terms = []
    for g in groups:
        z_g = cls[batch_id == g]
        if z_g.shape[0] < min_group:
            continue
        terms.append(term_fn(z_g))
    if not terms:
        return term_fn(cls)
    return torch.stack(terms).mean()


class JEPAReconBase(nn.Module):
    """Shared JEPA-with-reconstruction scaffolding over the ESM token encoder."""

    is_symmetric: bool = False  # Arm 2 sets this True (no EMA / no stopgrad)

    def __init__(
        self,
        esm_embeddings: np.ndarray,
        fallback_mask: np.ndarray,
        n_batches: int,
        d_model: int = 256,
        d_id_proj: int = 191,
        d_expr: int = 64,
        use_fallback_indicator: bool = True,
        n_layers: int = 4,
        n_heads: int = 4,
        predictor_layers: int = 2,
        dropout: float = 0.1,
        mask_context_frac: float = 0.30,
        n_target_blocks: int = 2,
        target_block_frac: float = 0.20,
        lambda_rec: float = 1.0,
        stabilization_weight: float = 0.01,
        within_batch_stabilization: bool = False,
        within_batch_min_group: int = 2,
        use_grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.mask_context_frac = mask_context_frac
        self.n_target_blocks = n_target_blocks
        self.target_block_frac = target_block_frac
        self.lambda_rec = lambda_rec
        self.stabilization_weight = stabilization_weight
        self.within_batch_stabilization = within_batch_stabilization
        self.within_batch_min_group = within_batch_min_group

        self.context_encoder = ESMGeneTokenEncoder(
            esm_embeddings=esm_embeddings,
            fallback_mask=fallback_mask,
            n_batches=n_batches,
            d_model=d_model,
            d_id_proj=d_id_proj,
            d_expr=d_expr,
            use_fallback_indicator=use_fallback_indicator,
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            use_grad_checkpointing=use_grad_checkpointing,
        )
        self.n_genes = self.context_encoder.n_genes
        self.predictor = JEPAPredictor(d_model, predictor_layers, n_heads, dropout)
        # Small per-gene reconstruction decoder: R^d_model -> R^1.
        self.decoder_rec = nn.Sequential(
            nn.Linear(d_model, max(16, d_model // 2)),
            nn.GELU(),
            nn.Linear(max(16, d_model // 2), 1),
        )
        self._build_target_encoder()

    # --- subclass hooks -------------------------------------------------
    def _build_target_encoder(self) -> None:
        raise NotImplementedError

    def _target_view(self, values: torch.Tensor, batch_id: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError

    def _stabilization_term(self, z: torch.Tensor) -> torch.Tensor:
        """Per-group (or global) anti-collapse term on a set of CLS embeddings."""
        raise NotImplementedError

    def _stabilization(self, cls: torch.Tensor, batch_id: torch.Tensor | None = None) -> torch.Tensor:
        """Global anti-collapse (default) or within-batch-group averaged (flagged).

        When ``within_batch_stabilization`` is set, the term is computed per
        technical-batch group and averaged (no global statistic), so separating
        the batch anchors no longer satisfies the regularizer."""
        if self.within_batch_stabilization:
            return _within_batch_average(cls, batch_id, self._stabilization_term, self.within_batch_min_group)
        return self._stabilization_term(cls)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:  # no-op for Arm 2
        return

    # --- shared -----------------------------------------------------------
    def _make_masks(self, device: torch.device) -> tuple[torch.Tensor, list[torch.Tensor]]:
        mask = sample_masks(
            n_genes=self.n_genes,
            ctx_frac=self.mask_context_frac,
            n_target_blocks=self.n_target_blocks,
            target_frac=self.target_block_frac,
        )
        return masks_to_torch(mask, device=device)

    def forward(
        self,
        values: torch.Tensor,
        batch_id: torch.Tensor | None = None,
        context_idx: torch.Tensor | None = None,
        target_blocks: list[torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        if context_idx is None or target_blocks is None:
            context_idx, target_blocks = self._make_masks(values.device)

        context_tokens = self.context_encoder(values, batch_id, context_idx)
        full_target_tokens = self._target_view(values, batch_id)

        predictions: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        recon_preds: list[torch.Tensor] = []
        recon_trues: list[torch.Tensor] = []
        for block in target_blocks:
            block = block.to(values.device)
            queries = self.context_encoder.gene_query(block)  # [k, d_model]
            pred = self.predictor(context_tokens, queries)  # [b, k, d_model]
            target = full_target_tokens.index_select(dim=1, index=block + 1)  # [b, k, d_model]
            if not self.is_symmetric:
                target = target.detach()  # stop-gradient on teacher (Arm 1)
            predictions.append(pred)
            targets.append(target)
            recon_preds.append(self.decoder_rec(pred).squeeze(-1))  # [b, k]
            recon_trues.append(values.index_select(dim=1, index=block))  # [b, k]

        return {
            "predictions": predictions,
            "targets": targets,
            "context_tokens": context_tokens,
            "target_tokens": full_target_tokens,
            "recon_preds": recon_preds,
            "recon_trues": recon_trues,
            "batch_id": batch_id,
        }

    def compute_loss(self, outputs: dict[str, torch.Tensor | list[torch.Tensor]]) -> ReconLossOutput:
        predictions = outputs["predictions"]
        targets = outputs["targets"]
        context_tokens = outputs["context_tokens"]
        target_tokens = outputs["target_tokens"]
        recon_preds = outputs["recon_preds"]
        recon_trues = outputs["recon_trues"]
        assert isinstance(predictions, list) and isinstance(targets, list)
        assert isinstance(context_tokens, torch.Tensor) and isinstance(target_tokens, torch.Tensor)
        assert isinstance(recon_preds, list) and isinstance(recon_trues, list)

        # (i) Predictive loss — match A0's smooth-L1 choice (held constant across arms).
        pred_loss = torch.stack(
            [F.smooth_l1_loss(p, t) for p, t in zip(predictions, targets, strict=True)]
        ).mean()

        # (ii) Reconstruction — MSE of decoded masked-gene latents vs true expression.
        recon_loss = torch.stack(
            [F.mse_loss(rp, rt) for rp, rt in zip(recon_preds, recon_trues, strict=True)]
        ).mean()

        # (iii) Stabilization on the CLS cell embedding (global or within-batch).
        cls = context_tokens[:, 0, :]
        batch_id = outputs.get("batch_id")
        stabilization = self._stabilization(cls, batch_id)

        loss = pred_loss + self.lambda_rec * recon_loss + self.stabilization_weight * stabilization
        target_std = target_tokens[:, 1:, :].std(dim=(0, 1), unbiased=False).mean()
        return ReconLossOutput(
            loss=loss,
            prediction_loss=pred_loss,
            recon_loss=recon_loss,
            stabilization_loss=stabilization,
            target_std=target_std,
        )

    @torch.no_grad()
    def encode(self, values: torch.Tensor, batch_id: torch.Tensor | None = None, use_target: bool = True) -> torch.Tensor:
        encoder = self.target_encoder if (use_target and not self.is_symmetric) else self.context_encoder
        return encoder(values, batch_id)[:, 0, :]


class JEPAArm1(JEPAReconBase):
    """Arm 1: ESM tokenization + reconstruction, A0 stabilization (VICReg + EMA)."""

    is_symmetric = False

    def _build_target_encoder(self) -> None:
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    def _target_view(self, values: torch.Tensor, batch_id: torch.Tensor | None) -> torch.Tensor:
        with torch.no_grad():
            return self.target_encoder(values, batch_id)

    def _stabilization_term(self, z: torch.Tensor) -> torch.Tensor:
        # VICReg variance hinge (matches A0 / current arm1 exactly), per-group when within-batch.
        std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
        return torch.mean(F.relu(1.0 - std))

    @torch.no_grad()
    def update_target_encoder(self, momentum: float) -> None:
        for tp, cp in zip(self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True):
            tp.data.mul_(momentum).add_(cp.data, alpha=1.0 - momentum)
        for tb, cb in zip(self.target_encoder.buffers(), self.context_encoder.buffers(), strict=True):
            tb.data.copy_(cb.data)


class JEPAArm2(JEPAReconBase):
    """Arm 2: ESM tokenization + reconstruction, SIGReg, EMA-free symmetric encoder."""

    is_symmetric = True

    def __init__(self, *args, sigreg_num_points: int = 17, sigreg_num_slices: int = 1024, **kwargs) -> None:
        self._sigreg_num_points = sigreg_num_points
        self._sigreg_num_slices = sigreg_num_slices
        super().__init__(*args, **kwargs)
        try:
            import lejepa
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "Arm 2/SIGReg requires the optional 'lejepa' package. "
                "Install the pinned LeJEPA dependency before training --arm arm2."
            ) from exc
        univariate_test = lejepa.univariate.EppsPulley(n_points=sigreg_num_points)
        self.sigreg_loss_fn = lejepa.multivariate.SlicingUnivariateTest(
            univariate_test=univariate_test,
            num_slices=sigreg_num_slices,
        )

    def _build_target_encoder(self) -> None:
        # Single shared encoder: target view uses the same trainable encoder.
        self.target_encoder = self.context_encoder

    def _target_view(self, values: torch.Tensor, batch_id: torch.Tensor | None) -> torch.Tensor:
        # No EMA, no stop-gradient: gradients flow through both views.
        return self.context_encoder(values, batch_id)

    def _stabilization_term(self, z: torch.Tensor) -> torch.Tensor:
        # SIGReg (LeJEPA Epps-Pulley slicing test), per-group when within-batch.
        return self.sigreg_loss_fn(z)
