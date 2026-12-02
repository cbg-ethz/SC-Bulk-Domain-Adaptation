"""Lightning wrapper for SCAD-style adversarial domain adaptation.

Training batches are (source (x, y), target (x, _)) pairs. A shared encoder feeds a
response head trained with BCE on source labels and a domain discriminator behind a
gradient-reversal layer; the objective is ``BCE_response + lam1 * BCE_domain``.
Validation runs on labelled source data; testing takes up to three loaders
(source test, target test, independent target) and reports full metrics per loader.
"""

import os
import sys

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.utilities import rank_zero_warn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from training_utils import calculate_all_metrics  # noqa: E402

from .modules import FX, MTLP, Discriminator  # noqa: E402

TEST_LOADER_PREFIXES = ("source_test", "target_test")
EXTRA_TEST_LOADER_PREFIX = "independent_target_test"


def _batch_ranking_scores(labels, probs):
    """AUROC (0.5 when the batch has a single class) and AUPRC of one batch."""
    labels, probs = labels.cpu(), probs.cpu()
    if torch.isnan(probs).any():
        return 0.5, labels.float().mean().item()
    hard = (labels.detach().numpy() >= 0.5).astype(int)
    scores = probs.detach().numpy()
    auroc = roc_auc_score(hard, scores) if len(np.unique(hard)) >= 2 else 0.5
    return auroc, average_precision_score(hard, scores)


def _clean_features(z):
    return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


def _as_probabilities(p):
    """Replace NaN/inf and keep values strictly inside (0, 1) for BCE."""
    return torch.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0).clamp(1e-9, 1 - 1e-9)


class SCADLightningModule(pl.LightningModule):
    def __init__(self, input_dim, h_dim, predictor_z_dim, dropout, lr, lam1):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = FX(dropout_rate=dropout, input_dim=input_dim, h_dim=h_dim)
        self.predictor = MTLP(dropout_rate=dropout, h_dim=h_dim, z_dim=predictor_z_dim)
        self.discriminator = Discriminator(dropout_rate=dropout, h_dim=h_dim)
        self.bce = nn.BCELoss()

    def forward(self, x):
        return self.encoder(x)

    # -- shared pieces ----------------------------------------------------------------
    def _respond(self, z, stage):
        """Response probabilities for features z; warns outside training if the head misbehaves."""
        raw = self.predictor(z)
        if stage != "train" and not torch.isfinite(raw).all():
            rank_zero_warn(f"[SCAD] Non-finite predictor outputs during {stage}; sanitized before use.")
        return _as_probabilities(raw)

    def _domain_adversarial_loss(self, feat_src, feat_tgt):
        """Discriminator BCE with source rows labelled 1 and target rows labelled 0."""
        n_src, n_tgt = feat_src.size(0), feat_tgt.size(0)
        is_source = torch.cat(
            [torch.ones(n_src, 1, device=self.device), torch.zeros(n_tgt, 1, device=self.device)], 0
        )
        p_source = _as_probabilities(self.discriminator(torch.cat([feat_src, feat_tgt], 0)))
        return self.bce(p_source, is_source)

    def _log_ranking(self, stage, labels, probs):
        auroc, auprc = _batch_ranking_scores(labels, probs)
        self.log(f"{stage}_auc", auroc, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{stage}_aupr", auprc, on_step=False, on_epoch=True, logger=True)

    # -- training / validation --------------------------------------------------------
    def _common_step(self, batch, batch_idx, phase):
        (x_src, y_src), (x_tgt, _) = batch
        y_src = y_src.view(-1, 1)
        feat_src, feat_tgt = self.encoder(x_src), self.encoder(x_tgt)

        if not (torch.isfinite(feat_src).all() and torch.isfinite(feat_tgt).all()):
            self.log(f"{phase}_encoder_non_finite", 1.0, on_step=True, on_epoch=False, prog_bar=False, logger=True)
            rank_zero_warn(
                f"[SCAD] Non-finite encoder activations during {phase}; sanitizing to keep training alive. "
                "Check the upstream preprocessing."
            )
            feat_src, feat_tgt = _clean_features(feat_src), _clean_features(feat_tgt)

        response = self._respond(feat_src, phase)
        classification_loss = self.bce(response, y_src.float())
        weighted_domain_loss = self.hparams.lam1 * self._domain_adversarial_loss(feat_src, feat_tgt)
        loss = classification_loss + weighted_domain_loss

        self.log(f"{phase}_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
        self.log(f"{phase}_loss_c", classification_loss, on_step=False, on_epoch=True, logger=True)
        self.log(f"{phase}_loss_dann", weighted_domain_loss, on_step=False, on_epoch=True, logger=True)
        self._log_ranking(phase, y_src, response)
        return loss

    def training_step(self, batch, batch_idx):
        return self._common_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y = y.view(-1, 1)
        z = self.encoder(x)
        if not torch.isfinite(z).all():
            self.log("val_encoder_non_finite", 1.0, on_step=False, on_epoch=True, prog_bar=False, logger=True)
            rank_zero_warn("[SCAD] Non-finite encoder activations during validation; sanitized before use.")
            z = _clean_features(z)
        response = self._respond(z, "validation")
        loss = self.bce(response, y.float())
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True)
        self._log_ranking("val", y, response)
        return {"val_loss": loss.detach()}

    # -- testing ----------------------------------------------------------------------
    def on_test_start(self):
        self._collected = {}

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        x, y = batch
        z = self.encoder(x)
        if not torch.isfinite(z).all():
            rank_zero_warn("[SCAD] Non-finite encoder activations during testing; sanitized before use.")
            z = _clean_features(z)
        record = {"preds": self._respond(z, "testing"), "labels": y}
        self._collected.setdefault(dataloader_idx, []).append(record)
        return record

    def on_test_epoch_end(self):
        for idx in sorted(self._collected):
            records = self._collected[idx]
            if not records:
                continue
            prefix = TEST_LOADER_PREFIXES[idx] if idx < len(TEST_LOADER_PREFIXES) else EXTRA_TEST_LOADER_PREFIX
            probs = torch.cat([r["preds"] for r in records]).cpu().numpy()
            labels = torch.cat([r["labels"] for r in records]).cpu().numpy()
            for name, value in calculate_all_metrics(labels, probs).items():
                self.log(f"{prefix}_{name}", value, logger=True)
        self._collected.clear()

    def configure_optimizers(self):
        # Only encoder, predictor and discriminator hold parameters (in that registration order).
        return torch.optim.Adagrad(self.parameters(), lr=self.hparams.lr)
