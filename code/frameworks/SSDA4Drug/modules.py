"""Independent implementation based on the description in Huang & Liu, Commun. Biol. 8, 530 (2025), doi:10.1038/s42003-025-07959-3."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _dense_block(in_features, out_features, dropout):
    """Linear -> BatchNorm -> ReLU -> Dropout."""
    return nn.Sequential(
        nn.Linear(in_features, out_features),
        nn.BatchNorm1d(out_features),
        nn.ReLU(),
        nn.Dropout(dropout),
    )


def _encoder(input_dim, hidden_dims, latent_dim, dropout):
    widths = [input_dim, *hidden_dims]
    layers = [_dense_block(a, b, dropout) for a, b in zip(widths[:-1], widths[1:])]
    layers.append(nn.Linear(widths[-1], latent_dim))
    return nn.Sequential(*layers)


def _decoder(latent_dim, hidden_dims, output_dim, dropout):
    reversed_dims = list(reversed(hidden_dims))
    layers = [nn.Linear(latent_dim, reversed_dims[0])]
    layers += [_dense_block(a, b, dropout) for a, b in zip(reversed_dims[:-1], reversed_dims[1:])]
    layers.append(nn.Linear(reversed_dims[-1], output_dim))
    return nn.Sequential(*layers)


class _ReverseGradient(torch.autograd.Function):
    """Identity on the forward pass, gradient scaled by -coeff on the backward pass."""

    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.coeff * grad_output, None


class MLP(nn.Module):
    """Feed-forward encoder mapping expression profiles to a latent vector."""

    def __init__(self, input_dim, latent_dim=128, h_dims=(512,), drop_out=0.3):
        super().__init__()
        self.net = _encoder(input_dim, h_dims, latent_dim, drop_out)

    def forward(self, x):
        return self.net(x)


class _Autoencoder(nn.Module):
    def __init__(self, input_dim, latent_dim, hidden_dims, dropout):
        super().__init__()
        self.encode = _encoder(input_dim, hidden_dims, latent_dim, dropout)
        self.decode = _decoder(latent_dim, hidden_dims, input_dim, dropout)

    def forward(self, x):
        z = self.encode(x)
        return z, self.decode(z)


class DAE(nn.Module):
    """Denoising autoencoder feature extractor.

    ``input_dim`` is the latent size handed to the predictor; ``AE_input_dim`` is the
    number of genes. Returns ``(latent, reconstruction)``.
    """

    corruption_rate = 0.2

    def __init__(self, input_dim=128, *, AE_input_dim, AE_h_dims=(512, 256), drop=0.1):
        super().__init__()
        self.autoencoder = _Autoencoder(AE_input_dim, input_dim, AE_h_dims, drop)
        # Never called in forward. The original model builds this extra head, which draws
        # from the torch RNG during init; keeping it makes parameter initialization (and
        # everything seeded downstream) bit-identical to the published benchmark runs.
        self.unused_head = Predictor(input_dim, 32)

    def forward(self, x):
        # Corrupt in train and eval mode alike, drawing from numpy's global RNG (as the original).
        corrupt = np.random.binomial(1, self.corruption_rate, size=(x.shape[0], x.shape[1]))
        corrupt = torch.from_numpy(corrupt).to(device=x.device, dtype=torch.bool)
        return self.autoencoder(x.masked_fill(corrupt, 0))


class Predictor(nn.Module):
    """Linear -> ReLU -> Dropout projection in front of the classifier head."""

    def __init__(self, input_dim, output_dim=32, drop_out=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, output_dim), nn.ReLU(), nn.Dropout(drop_out))

    def forward(self, x):
        return self.net(x)


class Predictor_adentropy(nn.Module):
    """Temperature-scaled cosine classifier used for minimax entropy training."""

    def __init__(self, num_class=2, inc=32, temp=0.05):
        super().__init__()
        self.prototypes = nn.Linear(inc, num_class, bias=False)
        self.temp = temp

    def forward(self, x, reverse=False, eta=0.1):
        if reverse:
            x = _ReverseGradient.apply(x, eta)
        return self.prototypes(F.normalize(x, p=2, dim=1)) / self.temp
