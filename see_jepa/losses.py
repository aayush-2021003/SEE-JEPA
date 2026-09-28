"""Latent alignment diagnostics and objectives."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def latent_alignment_loss(prediction: torch.Tensor, target: torch.Tensor,
                          l1_weight: float, cosine_weight: float):
    if prediction.shape != target.shape:
        raise ValueError(f"Latent shapes differ: {prediction.shape} vs {target.shape}")
    l1 = F.l1_loss(prediction.float(), target.float())
    cosine = 1.0 - F.cosine_similarity(prediction.float().flatten(1),
                                      target.float().flatten(1), dim=1).mean()
    return l1_weight * l1 + cosine_weight * cosine, {"latent_l1": l1, "latent_cosine": cosine}
