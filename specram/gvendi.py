r"""G-Vendi spectral-diversity score.

The G-Vendi score is the exponential of the von-Neumann entropy of the
normalised NTK Gram, ``V = exp(-sum_i p_i log p_i)`` with ``p_i = lambda_i / sum lambda``.
It measures the effective rank of the kernel; the teacher-student gap
``|V(Theta_T) - V(Theta_S)|`` is the quantity the paper's analysis bounds.
"""
from __future__ import annotations

import torch

__all__ = ["gvendi", "gvendi_from_measure"]


def gvendi(eigvals: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    r"""G-Vendi score from the eigenvalues of a PSD Gram:
    ``V = exp(-sum_i p_i log p_i)``, ``p_i = lambda_i / sum lambda``."""
    lam = eigvals.clamp_min(0) + eps
    p = lam / lam.sum()
    return torch.exp(-(p * p.log()).sum())


def gvendi_from_measure(nodes: torch.Tensor, weights: torch.Tensor, dim: int,
                        eps: float = 1e-12) -> torch.Tensor:
    r"""G-Vendi from an SLQ spectral measure on a ``dim``-dimensional operator.
    Uses ``tr(K) = dim * <lambda>`` and ``tr(K log K) = dim * <lambda log lambda>``,
    giving the von-Neumann entropy
    ``H = log(dim) + log<lambda> - <lambda log lambda> / <lambda>``."""
    lam = nodes.clamp_min(0) + eps
    m1 = (weights * lam).sum()                         # <lambda>
    mll = (weights * lam * lam.log()).sum()            # <lambda log lambda>
    H = torch.log(torch.tensor(float(dim), dtype=lam.dtype)) + m1.log() - mll / m1
    return torch.exp(H)
