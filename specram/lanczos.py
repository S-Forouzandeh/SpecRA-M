r"""Block Lanczos and stochastic Lanczos quadrature (SLQ).

Given only a matrix-vector product for a symmetric PSD operator (the empirical
NTK ``Theta``), SLQ estimates its spectral measure -- a set of nodes (Ritz
values) and weights -- from ``m`` Rademacher probes. The ``m`` probes are carried
as one ``[b, m]`` block and advanced by **block matvecs** (the paper's cost unit:
``k`` width-``m`` block-matvecs per kernel), with an independent Lanczos
recurrence and full reorthogonalisation per probe. The routines are written
functionally (no in-place writes) so the SLQ estimate is differentiable when the
matvec carries gradients.
"""
from __future__ import annotations
from typing import Callable, List, Optional, Tuple

import torch

__all__ = ["block_lanczos", "tridiag_eigh_batched", "slq_spectral_measure"]


def block_lanczos(matvec: Callable, dim: int, k: int, V0: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """``k``-step Lanczos run in parallel over the ``m`` columns of ``V0`` (block
    matvec ``matvec: [dim, m] -> [dim, m]``), full reorthogonalisation per column.
    Returns ``alpha`` [k, m] (diagonals) and ``beta`` [k-1, m] (off-diagonals),
    carrying gradients through whatever ``matvec`` closes over."""
    m = V0.shape[1]
    Q: List[torch.Tensor] = []
    alphas: List[torch.Tensor] = []
    betas: List[torch.Tensor] = []
    q = V0 / V0.norm(dim=0, keepdim=True)
    q_prev = torch.zeros_like(q)
    b_prev = q.new_zeros(m)
    for j in range(k):
        Q.append(q)
        w = matvec(q)                                   # [dim, m]
        a = (q * w).sum(0)                              # [m]
        alphas.append(a)
        w = w - a[None, :] * q - b_prev[None, :] * q_prev
        Qs = torch.stack(Q)                             # [j+1, dim, m]
        proj = torch.einsum("jdm,dm->jm", Qs, w)        # reorthogonalise per column
        w = w - torch.einsum("jdm,jm->dm", Qs, proj)
        if j < k - 1:
            bj = w.norm(dim=0)                          # [m]
            betas.append(bj)
            denom = torch.where(bj.detach() < 1e-12, torch.ones_like(bj), bj)
            q_prev, q, b_prev = q, w / denom[None, :], bj
    alpha = torch.stack(alphas)                         # [k, m]
    beta = torch.stack(betas) if betas else alpha.new_zeros(1, m)
    return alpha, beta


def tridiag_eigh_batched(alpha: torch.Tensor, beta: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eigendecomposition of the ``m`` symmetric tridiagonal matrices with
    diagonals ``alpha`` [k, m] and off-diagonals ``beta`` [k-1, m]. Built without
    in-place writes (differentiable). Returns eigenvalues [m, k] and vectors
    [m, k, k]."""
    k, m = alpha.shape
    T = torch.diag_embed(alpha.t())                     # [m, k, k]
    if k > 1:
        off = beta.t()                                  # [m, k-1]
        T = T + torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)
    return torch.linalg.eigh(T)


def slq_spectral_measure(matvec: Callable, dim: int, k: int, m: int,
                         generator: Optional[torch.Generator] = None,
                         dtype: Optional[torch.dtype] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-SLQ estimate of the operator's spectral measure. Returns
    ``(nodes, weights)`` with ``sum(weights) == 1``, aggregated over ``m``
    Rademacher probes carried as one block."""
    dtype = dtype or torch.get_default_dtype()
    kk = min(k, dim)
    V = torch.randint(0, 2, (dim, m), generator=generator, dtype=dtype) * 2 - 1
    alpha, beta = block_lanczos(matvec, dim, kk, V)
    evals, U = tridiag_eigh_batched(alpha, beta)        # [m, kk], [m, kk, kk]
    nodes = evals.reshape(-1)                           # [m*kk]
    weights = (U[:, 0, :] ** 2 / m).reshape(-1)         # [m*kk], sums to 1
    return nodes, weights
