r"""Empirical Neural Tangent Kernel for a single decision channel (paper Eq. (2)).

The per-step empirical NTK is the ``b x b`` cosine-normalised Gram whose entry
``(i, j)`` is the **Frobenius inner product of the full per-example logit
Jacobians**, normalised by their Frobenius norms::

    Theta_ij = <J_i, J_j>_F / (||J_i||_F ||J_j||_F),   J_i = d f(q_i) / d theta,

with ``f(q_i) in R^C`` the *entire* channel logit vector (not a scalar
reduction). Cosine normalisation fixes the diagonal to 1 and hence ``tr Theta =
b`` -- the convention the SLQ nodes and the theory (App. B.2) rely on.

Two equivalent constructions are provided:

* ``ntk_gram`` / ``ntk_gram_diff`` -- form the Gram explicitly (``jacrev`` for the
  frozen teacher, ``autograd`` with ``create_graph`` for the differentiable
  student). Exact; used as the definition and for verification.
* ``ntk_matvec`` -- the matrix-free operator ``v |-> Theta v`` built from
  vector-Jacobian / Jacobian-vector products, summed over output directions
  (Eq. (3)); the Jacobian is never materialised. This is the scalable path used
  for the frozen teacher at LLM scale.

The output contraction ``<J_i, J_j>_F = sum_c <grad f_{i,c}, grad f_{j,c}>`` is
realised either exactly (one VJP/JVP per output coordinate, for small ``C``) or
by ``n_proj`` random Rademacher output projections (an unbiased estimator for
large vocabularies).
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.func import functional_call, jacrev, jvp, vjp

__all__ = ["channel_logits", "cosine_normalize", "ntk_gram",
           "ntk_gram_diff", "ntk_matvec"]


def channel_logits(model: nn.Module, diff_keys: List[str], x, channel: str):
    """Return ``(f, theta_diff)`` where ``f(theta_diff) -> [b, C]`` are the full
    logits of ``channel``. Parameters in ``diff_keys`` are the NTK variables (the
    paper's "last L layers"); all others are held fixed."""
    allp = dict(model.named_parameters())
    theta_diff = {k: v for k, v in allp.items() if k in diff_keys}
    theta_fixed = {k: v.detach() for k, v in allp.items() if k not in diff_keys}

    def f(td: Dict[str, torch.Tensor]) -> torch.Tensor:
        return functional_call(model, {**theta_fixed, **td}, (x,))[channel]   # [b, C]

    return f, theta_diff


def cosine_normalize(Ku: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Cosine-normalise an unnormalised Gram: ``K_ij = Ku_ij / (d_i d_j)``,
    ``d_i = sqrt(Ku_ii)``. Yields unit diagonal and ``tr K = b`` (Eq. (2))."""
    d = Ku.diagonal().clamp_min(eps).sqrt()
    return Ku / (d[:, None] * d[None, :])


def _gram_from_jac(Jf: torch.Tensor) -> torch.Tensor:
    """``Ku_ij = sum_c <grad f_{i,c}, grad f_{j,c}>`` from ``Jf`` of shape [b, C, P]."""
    return torch.einsum("icp,jcp->ij", Jf, Jf)


def ntk_gram(f: Callable, theta_diff: Dict[str, torch.Tensor], b: int) -> torch.Tensor:
    """Cosine-normalised NTK Gram via ``jacrev`` (frozen teacher / verification;
    not differentiable w.r.t. leaf parameters)."""
    J = jacrev(f)(theta_diff)
    C = next(iter(J.values())).shape[1]
    Jf = torch.cat([j.reshape(b, C, -1) for j in J.values()], dim=-1)   # [b, C, P]
    return cosine_normalize(_gram_from_jac(Jf))


def ntk_gram_diff(model: nn.Module, diff_params: List[torch.Tensor],
                  x, channel: str) -> torch.Tensor:
    """Cosine-normalised NTK Gram built with ``autograd`` (``create_graph=True``)
    so the spectrum backpropagates to the student's leaf parameters. Materialises
    the per-example logit Jacobian [b, C, P] -- exact, used at reference scale."""
    out = model(x)[channel]                            # [b, C], in the graph
    b, C = out.shape
    rows: List[torch.Tensor] = []
    for i in range(b):
        for c in range(C):
            g = torch.autograd.grad(out[i, c], diff_params, create_graph=True,
                                    retain_graph=True, allow_unused=True)
            g = [gi if gi is not None else torch.zeros_like(p)
                 for gi, p in zip(g, diff_params)]
            rows.append(torch.cat([gi.reshape(-1) for gi in g]))
    Jf = torch.stack(rows).reshape(b, C, -1)           # [b, C, P]
    return cosine_normalize(_gram_from_jac(Jf))


def _output_projections(C: int, n_proj: Optional[int], dtype: torch.dtype,
                        generator: Optional[torch.Generator]):
    """Return ``(projs [R, C], average)``. Exact one-hot basis when ``n_proj`` is
    ``None`` or ``>= C`` (``average=False``); otherwise ``n_proj`` Rademacher rows
    giving an unbiased estimator of the output contraction (``average=True``)."""
    if n_proj is None or n_proj >= C:
        return torch.eye(C, dtype=dtype), False
    R = torch.randint(0, 2, (n_proj, C), generator=generator, dtype=dtype) * 2 - 1
    return R, True


def ntk_matvec(f: Callable, theta_diff: Dict[str, torch.Tensor], b: int,
               n_proj: Optional[int] = None,
               generator: Optional[torch.Generator] = None,
               dtype: Optional[torch.dtype] = None) -> Callable:
    r"""Return a closure ``V |-> Theta V`` for the cosine-normalised NTK, matrix
    free. Accepts ``V`` of shape ``[b]`` or ``[b, m]`` (block matvec). The
    unnormalised action ``Theta^u V = sum_r J_{s_r}(J_{s_r}^T V)`` uses one
    VJP+JVP per output direction ``s_r = <proj_r, f>`` (Eq. (3)); the diagonal for
    cosine normalisation is recovered from ``b`` probes. No Jacobian is formed."""
    dtype = dtype or torch.get_default_dtype()
    C = f(theta_diff).shape[1]
    projs, average = _output_projections(C, n_proj, dtype, generator)
    R = projs.shape[0]

    # One scalar function + VJP closure per output direction s_r = <proj_r, f>.
    sfns: List[Callable] = []
    vjps: List[Callable] = []
    for r in range(R):
        pr = projs[r]
        sf = (lambda pr: (lambda td: (f(td) * pr).sum(-1)))(pr)   # td -> [b]
        sfns.append(sf)
        vjps.append(vjp(sf, theta_diff)[1])

    def theta_u_vec(v: torch.Tensor) -> torch.Tensor:             # v [b] -> [b]
        acc = v.new_zeros(b)
        for r in range(R):
            w = vjps[r](v)[0]                                     # J_{s_r}^T v
            acc = acc + jvp(sfns[r], (theta_diff,), (w,))[1]      # J_{s_r} w
        return acc / R if average else acc

    def theta_u(V: torch.Tensor) -> torch.Tensor:                 # [b] or [b, m]
        if V.dim() == 1:
            return theta_u_vec(V)
        return torch.stack([theta_u_vec(V[:, j]) for j in range(V.shape[1])], dim=1)

    eye = torch.eye(b, dtype=dtype)
    d = torch.stack([theta_u_vec(eye[i])[i] for i in range(b)]).clamp_min(1e-12).sqrt()

    def matvec(V: torch.Tensor) -> torch.Tensor:
        scale = d if V.dim() == 1 else d[:, None]
        return theta_u(V / scale) / scale

    return matvec
