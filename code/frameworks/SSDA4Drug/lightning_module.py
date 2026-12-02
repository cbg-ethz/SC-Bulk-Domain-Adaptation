"""Lightning wrapper for SSDA4Drug-style semi-supervised domain adaptation.

Each training batch is a dict with up to three entries:
``source`` (x, y), ``labeled_target`` (x, y) and ``unlabeled_target`` (x, _).
The objective sums
  * weighted BCE on labelled source cells and, scaled by ``lambda_sup_t``, on the few
    labelled target cells (plus optional DAE reconstruction terms),
  * minimax entropy on unlabelled target cells (Saito et al., ICCV 2019): the cosine
    head sees detached features through a gradient-reversal layer, so it is pushed to
    raise entropy, while the encoder path lowers it,
  * an optional fast-gradient (FGM) term: entropy at features shifted by
    ``fgm_eps`` along the normalized entropy gradient.
Validation and test take a single (x, y) loader.
"""

import itertools
from typing import Optional

import pytorch_lightning as pl
import torch
from torch import nn
from torch.nn import functional as F


def _mean_entropy(logits, eps=1e-8):
    probs = F.softmax(logits, dim=1)
    return -torch.sum(probs * torch.log(probs + eps), dim=1).mean()


def _unit_rows(v, eps=1e-12):
    return v / (torch.linalg.norm(v, ord=2, dim=1, keepdim=True) + eps)


def _binary_targets(labels):
    """Soft labels in [0, 1] and their hard 0/1 version."""
    flat = labels.view(-1).float()
    return flat.clamp(0.0, 1.0), (flat >= 0.5).long()


def _score_margin(logits):
    """Turn (N, 2) logits into the logit of class 1 vs class 0; (N,) or (N, 1) pass through."""
    if logits.dim() == 1 or logits.size(-1) == 1:
        return logits.view(-1)
    if logits.size(-1) < 2:
        raise ValueError("Expected binary classification logits.")
    return logits[:, 1] - logits[:, 0]


class SSDA4DrugLightningModule(pl.LightningModule):
    def __init__(
        self,
        feature_extractor: nn.Module,
        predictor: nn.Module,
        predictor_adentropy: nn.Module,
        uses_dae: bool = False,
        num_classes: int = 2,
        lr_f: float = 1e-3,
        lr_c: float = 1e-3,
        weight_decay: float = 0.0,
        lambda_sup_t: float = 1.0,
        lambda_ent: float = 0.1,
        lambda_fgm: float = 0.2,
        ent_temp: float = 0.05,
        grl_eta: float = 1.0,
        fgm_eps: float = 1e-2,
        class_weights: Optional[torch.Tensor] = None,
        lambda_rec_source: float = 1.0,
        lambda_rec_target: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["feature_extractor", "predictor", "predictor_adentropy", "class_weights"])
        self.encoder = feature_extractor
        self.projector = predictor
        self.cosine_head = predictor_adentropy
        self.encoder_returns_recon = uses_dae
        self.num_classes = num_classes
        self.register_buffer("per_class_weight", torch.tensor([]) if class_weights is None else class_weights)
        self.mse = nn.MSELoss()

    # -- building blocks --------------------------------------------------------------
    def _embed(self, x):
        """Return (features, reconstruction or None)."""
        if self.encoder_returns_recon:
            return self.encoder(x.clone())
        return self.encoder(x), None

    def _logits(self, hidden):
        return self.cosine_head(hidden, reverse=False)

    def _bce(self, logits, labels):
        soft, _ = _binary_targets(labels)
        soft = soft.to(logits.device)
        per_sample = F.binary_cross_entropy_with_logits(_score_margin(logits), soft, reduction="none")
        if self.per_class_weight.numel() >= 2:
            w = self.per_class_weight.to(logits.device)
            per_sample = per_sample * ((1.0 - soft) * w[0] + soft * w[1])
        return per_sample.mean()

    @staticmethod
    def _accuracy(logits, labels):
        return (logits.argmax(1) == _binary_targets(labels)[1]).float().mean()

    def _supervised_terms(self, x, y, ce_scale, rec_scale, tag, rec_tag, acc_in_bar):
        """Classification (and reconstruction) loss on one labelled domain; returns the terms in summation order."""
        z, recon = self._embed(x)
        logits = self._logits(self.projector(z))
        ce = self._bce(logits, y) if ce_scale is None else self._bce(logits, y) * ce_scale
        self.log(f"train/loss_{tag}", ce, on_step=True, on_epoch=True, prog_bar=False)
        with torch.no_grad():
            self.log(f"train/acc_{tag}", self._accuracy(logits, y), on_step=True, on_epoch=True, prog_bar=acc_in_bar)
        terms = [ce]
        if recon is not None and rec_scale > 0:
            rec = self.mse(recon, x) * rec_scale
            self.log(f"train/loss_rec_{rec_tag}", rec, on_step=True, on_epoch=True, prog_bar=False)
            terms.append(rec)
        return terms

    def _unlabelled_terms(self, x):
        hp = self.hparams
        # Head-only branch: no graph back into encoder/projector; the reversal makes the
        # head ascend the entropy.
        with torch.no_grad():
            frozen_hidden = self.projector(self._embed(x)[0])
        ent_head = _mean_entropy(self.cosine_head(frozen_hidden, reverse=True, eta=hp.grl_eta))
        # Encoder branch: ordinary forward, entropy descended by encoder and projector.
        hidden = self.projector(self._embed(x)[0])
        ent_enc = _mean_entropy(self._logits(hidden))

        half = 0.5 * hp.lambda_ent
        self.log("train/loss_pred_rev_ent", ent_head * half, on_step=True, on_epoch=True, prog_bar=False)
        self.log("train/loss_enc_ent", ent_enc * half, on_step=True, on_epoch=True, prog_bar=False)
        terms = [(ent_head + ent_enc) * half]

        if hp.lambda_fgm > 0 and hp.fgm_eps > 0:
            probe = hidden.detach().requires_grad_(True)
            (direction,) = torch.autograd.grad(_mean_entropy(self._logits(probe)), probe)
            if direction is not None:
                shifted = hidden + (hp.fgm_eps * _unit_rows(direction)).detach()
                fgm = _mean_entropy(self._logits(shifted)) * hp.lambda_fgm
                self.log("train/loss_fgm_ent", fgm, on_step=True, on_epoch=True, prog_bar=False)
                terms.append(fgm)
        return terms

    # -- Lightning hooks --------------------------------------------------------------
    def forward(self, x):
        return self._logits(self.projector(self._embed(x)[0]))

    def training_step(self, batch, batch_idx):
        hp = self.hparams
        xs, ys = batch.get("source", (None, None))
        xl, yl = batch.get("labeled_target", (None, None))
        xu, _ = batch.get("unlabeled_target", (None, None))

        # Order matters: every encoder call may draw from the torch/numpy RNGs.
        terms = []
        if xs is not None and ys is not None:
            terms += self._supervised_terms(xs, ys, None, hp.lambda_rec_source, "source", "source", True)
        if xl is not None and yl is not None and hp.lambda_sup_t > 0:
            terms += self._supervised_terms(xl, yl, hp.lambda_sup_t, hp.lambda_rec_target, "tgt_sup", "target", False)
        if xu is not None:
            terms += self._unlabelled_terms(xu)

        objective = 0.0
        for term in terms:
            objective = objective + term
        self.log("train/loss_total", objective, on_step=True, on_epoch=True, prog_bar=True)
        return objective

    def _evaluate(self, batch, stage):
        x, y = batch
        logits = self(x)
        loss, acc = self._bce(logits, y), self._accuracy(logits, y)
        bar = stage == "val"
        self.log(f"{stage}/loss", loss, on_epoch=True, prog_bar=bar)
        self.log(f"{stage}/acc", acc, on_epoch=True, prog_bar=bar)
        return {f"{stage}_loss": loss, f"{stage}_acc": acc}

    def validation_step(self, batch, batch_idx):
        return self._evaluate(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._evaluate(batch, "test")

    def configure_optimizers(self):
        hp = self.hparams
        return torch.optim.Adam(
            [
                {
                    "params": itertools.chain(self.encoder.parameters(), self.projector.parameters()),
                    "lr": hp.lr_f,
                    "weight_decay": hp.weight_decay,
                },
                {"params": self.cosine_head.parameters(), "lr": hp.lr_c, "weight_decay": hp.weight_decay},
            ]
        )
