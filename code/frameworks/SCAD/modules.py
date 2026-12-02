"""Independent implementation based on the description in Zheng et al., Adv. Sci. 10, 2204113 (2023), doi:10.1002/advs.202204113."""

import torch
from torch import nn


class _FlipGradient(torch.autograd.Function):
    """Identity on the forward pass, negated gradient on the backward pass."""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -grad_output


def _leaky_stack(width, dropout, depth=3):
    """``depth`` x [Linear(width, width) -> Dropout -> LeakyReLU]."""
    layers = []
    for _ in range(depth):
        layers += [nn.Linear(width, width), nn.Dropout(dropout), nn.LeakyReLU()]
    return nn.Sequential(*layers)


class FX(nn.Module):
    """Shared feature extractor applied to bulk and single-cell profiles."""

    def __init__(self, dropout_rate, input_dim, h_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, h_dim),
            nn.BatchNorm1d(h_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

    def forward(self, x):
        return self.net(x)


class MTLP(nn.Module):
    """Drug-response head; returns sensitivity probabilities of shape (N, 1)."""

    def __init__(self, dropout_rate, h_dim, z_dim):
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(h_dim, z_dim),
            nn.BatchNorm1d(z_dim),
            nn.Dropout(dropout_rate),
            nn.ReLU(),
        )
        self.classify = nn.Sequential(
            _leaky_stack(z_dim, dropout_rate),
            nn.Linear(z_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.classify(self.project(x))


class Discriminator(nn.Module):
    """Domain classifier behind a gradient-reversal layer; returns P(source) of shape (N, 1)."""

    def __init__(self, dropout_rate, h_dim):
        super().__init__()
        self.hidden = _leaky_stack(h_dim, dropout_rate)
        self.to_logit = nn.Linear(h_dim, 1)
        # Dropout on the logit itself is unusual but kept so training matches the benchmark runs.
        self.logit_dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        logit = self.to_logit(self.hidden(_FlipGradient.apply(x)))
        return torch.sigmoid(self.logit_dropout(logit))
