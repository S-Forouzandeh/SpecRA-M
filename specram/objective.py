r"""On-policy rollout and the full SpecRA-M training objective.

The student rolls out with live tool and memory execution, taking the teacher's
action with probability ``rho`` (teacher-forcing) and its own otherwise. The
objective assembles the base KD loss, the curriculum-weighted multi-channel
spectral-alignment term, and the tool/memory decision KLs:

    L_total = L_KD
            + lam * sum_{t,l} alpha^{(t,l)} * ( L^{LM} + gamma_a L^{tool} + gamma_m L^{mem} )
            + beta_a * sum_t L_tool  +  beta_m * sum_t L_mem

``rho`` and the Sinkhorn ``eps`` are annealed over training with ``anneal``:
teacher-forced -> student-driven, and coarse -> fine spectral alignment.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from .channels import SpecCfg, channel_align_loss, decision_kl, curriculum_weights
from .metrics import decision_agreement, state_overlap

__all__ = ["LossCfg", "Rollout", "rollout", "kd_base_loss", "specram_loss", "anneal"]


@dataclass
class LossCfg:
    """Objective coefficients (defaults follow the paper's operating point)."""
    lam: float = 1.0          # weight on the spectral term
    gamma_a: float = 0.5      # tool-channel spectral weight
    gamma_m: float = 0.5      # memory-channel spectral weight
    beta_a: float = 1.0       # tool decision-KL weight
    beta_m: float = 1.0       # memory decision-KL weight
    tau_tool: float = 2.0
    tau_mem: float = 2.0
    n_groups: int = 2         # number of "last L layer" groups (paper: L=4; 2 for the toy agent)
    tau_curr: float = 1.0     # curriculum temperature tau (Eq. 7)


def anneal(step: int, start: float, end: float, tau: float) -> float:
    """Exponential schedule ``end + (start - end) * exp(-step / tau)`` used for the
    rollout mixing ``rho`` (``1 -> rho_inf``) and the Sinkhorn ``eps``
    (``1e-1 -> 1e-3``)."""
    return end + (start - end) * math.exp(-step / tau)


@dataclass
class Rollout:
    states: List[torch.Tensor] = field(default_factory=list)   # per-step inputs [b, d]
    tool_overlap: float = 0.0   # rollout-overlap: teacher prob. of student action > 1e-3
    mem_overlap: float = 0.0    # memory-overlap: teacher prob. of student mem-op > 1e-3
    tool_agr: float = 0.0       # ToolAgr: arg-max tool agreement at coupled states
    mem_agr: float = 0.0        # MemAgr: arg-max memory-op agreement at coupled states


def rollout(student, teacher, env, T: int, rho: float,
            generator: torch.Generator) -> Rollout:
    """On-policy rollout with teacher-forcing probability ``rho``. Caches the
    per-step inputs so the channel NTKs can be computed at each decision point.
    Tracks, at each visited (coupled) state, the paper's overlap diagnostics
    (teacher probability of the student's choice above 1e-3) and the arg-max
    agreement rates ToolAgr / MemAgr."""
    s = env.reset()
    roll = Rollout()
    tool_ov = mem_ov = tool_ag = mem_ag = 0.0
    for _ in range(T):
        roll.states.append(s.detach().clone())
        with torch.no_grad():
            so, to = student(s), teacher(s)
        src = to if (torch.rand((), generator=generator) < rho) else so
        tool_ov += state_overlap(to["tool"], so["tool"].argmax(-1))
        mem_ov += state_overlap(to["mem_op"], so["mem_op"].argmax(-1))
        tool_ag += decision_agreement(to["tool"], so["tool"])
        mem_ag += decision_agreement(to["mem_op"], so["mem_op"])
        s = env.step(src["tool"].argmax(-1), src["mem_op"], src["mem"][:, 4:])
    n = max(T, 1)
    roll.tool_overlap, roll.mem_overlap = tool_ov / n, mem_ov / n
    roll.tool_agr, roll.mem_agr = tool_ag / n, mem_ag / n
    return roll


def kd_base_loss(teacher, student, x) -> torch.Tensor:
    """Standard output KD on the reasoning channel (Hinton) -- the ``L_KD`` term."""
    with torch.no_grad():
        t = teacher(x)["reason"]
    return decision_kl(t, student(x)["reason"], tau=2.0)


def specram_loss(student, teacher, roll: Rollout, spec: SpecCfg, lc: LossCfg
                 ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Assemble the full SpecRA-M objective; returns ``(loss, logs)``."""
    s_groups = student.last_layer_keys(lc.n_groups)
    t_groups = teacher.last_layer_keys(lc.n_groups)

    lm_terms, combined = [], []
    for x in roll.states:                                  # steps t
        for sg, tg in zip(s_groups, t_groups):             # layer groups l
            lm = channel_align_loss(teacher, student, tg, sg, x, x, "reason", spec)
            to = channel_align_loss(teacher, student, tg, sg, x, x, "tool", spec)
            me = channel_align_loss(teacher, student, tg, sg, x, x, "mem", spec)
            lm_terms.append(lm)
            combined.append(lm + lc.gamma_a * to + lc.gamma_m * me)
    alpha = curriculum_weights(lm_terms, tau=lc.tau_curr)
    spectral = (alpha * torch.stack(combined)).sum()

    zero = next(student.parameters()).new_zeros(())
    tool_kl = zero.clone()
    mem_kl = zero.clone()
    for x in roll.states:
        with torch.no_grad():
            to = teacher(x)
        so = student(x)
        tool_kl = tool_kl + decision_kl(to["tool_op"], so["tool_op"], lc.tau_tool)
        mem_kl = mem_kl + decision_kl(to["mem_op"], so["mem_op"], lc.tau_mem)

    l_kd = kd_base_loss(teacher, student, roll.states[0])
    total = l_kd + lc.lam * spectral + lc.beta_a * tool_kl + lc.beta_m * mem_kl
    logs = dict(total=total.detach().item(), kd=l_kd.detach().item(),
                spectral=spectral.detach().item(), tool_kl=tool_kl.detach().item(),
                mem_kl=mem_kl.detach().item(),
                tool_overlap=roll.tool_overlap, mem_overlap=roll.mem_overlap,
                tool_agr=roll.tool_agr, mem_agr=roll.mem_agr)
    return total, logs
