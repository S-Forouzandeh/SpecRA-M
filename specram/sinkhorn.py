r"""Debiased Sinkhorn divergence between two 1-D spectral measures.

The alignment objective transports the *spectral measure* of the NTK Gram (its
eigenvalue distribution on the real line), not the output logits. The debiased
Sinkhorn divergence
``S_eps(a, b) = OT_eps(a, b) - 1/2 OT_eps(a, a) - 1/2 OT_eps(b, b)``
is symmetric, non-negative, and zero iff the measures coincide; ``OT_eps`` is the
entropic-regularised optimal transport, solved with a numerically stable
log-domain Sinkhorn loop.

Because the NTK Gram is cosine-normalised (``tr Theta = b``, mean eigenvalue 1),
the eigenvalues already live on a common, scale-free axis, so the measures are
formed directly from the spectrum -- no extra rescaling.
"""
from __future__ import annotations
from typing import Tuple

import torch

__all__ = ["sinkhorn_divergence", "spectral_measure", "slq_measure"]

Measure = Tuple[torch.Tensor, torch.Tensor]   # (weights, support)


def _sinkhorn_ot(aw, ax, bw, bx, eps: float, n_iter: int = 200) -> torch.Tensor:
    """Entropic OT cost ``OT_eps(a, b)`` between weighted 1-D measures (log-domain),
    with squared-Euclidean cost on the eigenvalue line."""
    C = (ax[:, None] - bx[None, :]) ** 2
    log_a = aw.clamp_min(1e-12).log()
    log_b = bw.clamp_min(1e-12).log()
    f = torch.zeros_like(aw)
    g = torch.zeros_like(bw)
    for _ in range(n_iter):
        f = -eps * torch.logsumexp((g[None, :] - C) / eps + log_b[None, :], dim=1)
        g = -eps * torch.logsumexp((f[:, None] - C) / eps + log_a[:, None], dim=0)
    logP = (f[:, None] + g[None, :] - C) / eps + log_a[:, None] + log_b[None, :]
    return (torch.exp(logP) * C).sum()


def sinkhorn_divergence(a: Measure, b: Measure, eps: float, n_iter: int = 200
                        ) -> torch.Tensor:
    r"""Debiased Sinkhorn divergence ``S_eps(a, b)``. Each measure is a
    ``(weights, support)`` pair. ``S_eps(a, a) == 0`` and ``S_eps >= 0``."""
    aw, ax = a
    bw, bx = b
    ot = _sinkhorn_ot(aw, ax, bw, bx, eps, n_iter)
    aa = _sinkhorn_ot(aw, ax, aw, ax, eps, n_iter)
    bb = _sinkhorn_ot(bw, bx, bw, bx, eps, n_iter)
    return (ot - 0.5 * aa - 0.5 * bb).clamp_min(0.0)


def spectral_measure(eigvals: torch.Tensor) -> Measure:
    """Uniform-weight empirical spectral measure from the eigenvalues of a
    cosine-normalised Gram (already mean-1, so no rescaling)."""
    lam = eigvals.clamp_min(0)
    w = torch.full_like(lam, 1.0 / lam.numel())
    return w, lam


def slq_measure(nodes: torch.Tensor, weights: torch.Tensor) -> Measure:
    """Spectral measure from a block-SLQ ``(nodes, weights)`` estimate of a
    cosine-normalised operator (weights already sum to 1)."""
    lam = nodes.clamp_min(0)
    return weights / weights.sum(), lam
