r"""Per-channel spectral alignment, decision-policy KL, and the curriculum.

Each of the three decision channels -- reasoning, tool/action, and episodic
memory -- has its own empirical NTK (Eq. (2)); aligning the student's spectrum to
the teacher's (per step, per layer) is the spectral-transfer signal. Discrete
tool and memory *operations* are matched with a temperature-scaled forward KL. A
detached, step-aware curriculum weights channels by the reasoning-spectrum gap.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from .ntk import channel_logits, ntk_gram, ntk_gram_diff, ntk_matvec
from .lanczos import slq_spectral_measure
from .sinkhorn import spectral_measure, slq_measure, sinkhorn_divergence

__all__ = ["SpecCfg", "channel_spectrum", "channel_align_loss",
           "decision_kl", "curriculum_weights"]


@dataclass
class SpecCfg:
    """Spectral-estimation configuration (m, k follow the paper; eps is annealed
    from 1e-1 to 1e-3 during training, see ``anneal``)."""
    k: int = 20               # Lanczos steps
    m: int = 8                # SLQ probes (block width)
    eps: float = 0.05         # Sinkhorn entropic regulariser (annealed in training)
    backend: str = "exact"    # "exact" (eigvalsh) | "slq" (block Lanczos)
    n_proj: Optional[int] = None   # output projections for the matrix-free matvec
                                   # (None => exact one-hot contraction)


SpectrumOut = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]


def channel_spectrum(model, diff_keys: List[str], x, channel: str,
                     cfg: SpecCfg, differentiable: bool) -> SpectrumOut:
    """Channel NTK spectrum as eigenvalues (``exact``) or a block-SLQ measure
    (``slq``). The frozen-teacher ``slq`` path is matrix-free (VJP/JVP operator,
    no Jacobian); the differentiable student path forms the (autograd) Gram so
    gradients flow, then reads its spectrum exactly or via SLQ."""
    b = x.shape[0]
    if differentiable:
        dparams = [p for n, p in model.named_parameters() if n in diff_keys]
        K = ntk_gram_diff(model, dparams, x, channel)
        if cfg.backend == "exact":
            return torch.linalg.eigvalsh(K)
        elif cfg.backend == "slq":
            nodes, w = slq_spectral_measure(lambda V: K @ V, b, cfg.k, cfg.m,
                                            dtype=K.dtype)
            return nodes, w
        raise ValueError(f"unknown backend {cfg.backend!r}")

    f, td = channel_logits(model, diff_keys, x, channel)
    if cfg.backend == "exact":
        return torch.linalg.eigvalsh(ntk_gram(f, td, b)).detach()
    elif cfg.backend == "slq":
        dtype = next(model.parameters()).dtype
        matvec = ntk_matvec(f, td, b, n_proj=cfg.n_proj, dtype=dtype)
        nodes, w = slq_spectral_measure(matvec, b, cfg.k, cfg.m, dtype=dtype)
        return nodes.detach(), w.detach()
    raise ValueError(f"unknown backend {cfg.backend!r}")


def _measure(spec: SpectrumOut) -> Tuple[torch.Tensor, torch.Tensor]:
    return slq_measure(*spec) if isinstance(spec, tuple) else spectral_measure(spec)


def channel_align_loss(teacher, student, t_keys: List[str], s_keys: List[str],
                       xt, xs, channel: str, cfg: SpecCfg) -> torch.Tensor:
    """Per-(step, layer, channel) debiased-Sinkhorn alignment of the student NTK
    spectrum to the detached teacher spectrum."""
    a = _measure(channel_spectrum(teacher, t_keys, xt, channel, cfg, differentiable=False))
    b = _measure(channel_spectrum(student, s_keys, xs, channel, cfg, differentiable=True))
    return sinkhorn_divergence(a, b, cfg.eps)


def decision_kl(teacher_logits: torch.Tensor, student_logits: torch.Tensor,
                tau: float = 1.0) -> torch.Tensor:
    r"""Temperature-scaled forward KL on a discrete decision categorical (tool or
    memory operation): ``tau^2 * KL( softmax(t/tau) || softmax(s/tau) )``."""
    pt = F.softmax(teacher_logits / tau, dim=-1)
    log_pt = F.log_softmax(teacher_logits / tau, dim=-1)
    log_ps = F.log_softmax(student_logits / tau, dim=-1)
    return (tau ** 2) * (pt * (log_pt - log_ps)).sum(-1).mean()


def curriculum_weights(lm_align_per_tl: List[torch.Tensor],
                       tau: float = 1.0) -> torch.Tensor:
    r"""Detached step/layer curriculum weights from the reasoning channel (Eq. 7):
    ``alpha^{(t,l)} = softmax_{t,l}( detach(L^{LM}_align) / tau )``. Steps/layers
    with a larger reasoning-spectrum gap are emphasised."""
    g = torch.stack([d.detach() for d in lm_align_per_tl])
    return torch.softmax(g / tau, dim=0)
