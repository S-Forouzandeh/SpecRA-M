#!/usr/bin/env python3
r"""Tiny end-to-end SpecRA-M training run on the toy agent + episodic env.

    python examples/train_toy.py

Distils a smaller student toward a larger (frozen) teacher and prints the
objective terms, the tool/memory agreement with the teacher, and the
teacher-student G-Vendi gap. Float64 is used so the spectral quantities are
well-conditioned at this scale. The Sinkhorn ``eps`` and the rollout mixing
``rho`` are annealed with ``anneal`` (coarse->fine, teacher-forced->student-driven).
"""
import torch

from specram import (ToyAgent, ToyEpisodicEnv, SpecCfg, LossCfg, rollout,
                     specram_loss, channel_spectrum, gvendi, anneal)

torch.set_default_dtype(torch.float64)


def gvendi_gap(teacher, student, x, spec):
    gaps = []
    for ch in ("reason", "tool", "mem"):
        lt = channel_spectrum(teacher, teacher.last_layer_keys(2)[1], x, ch, spec, False)
        ls = channel_spectrum(student, student.last_layer_keys(2)[1], x, ch, spec, False)
        gaps.append(abs(float(gvendi(lt) - gvendi(ls))))
    return sum(gaps) / len(gaps)


def main(steps: int = 24):
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    teacher = ToyAgent(d_h=40, seed=1)
    student = ToyAgent(d_h=24, seed=2)
    for p in teacher.parameters():
        p.requires_grad_(False)

    env = ToyEpisodicEnv(b=8, seed=7)
    spec = SpecCfg(backend="exact")
    lc = LossCfg(n_groups=2)
    opt = torch.optim.Adam(student.parameters(), lr=5e-3)
    x_eval = torch.randn(8, 12, generator=torch.Generator().manual_seed(99))

    hdr = f"{'step':>4} {'total':>8} {'spectral':>9} {'tool_kl':>8} {'mem_kl':>8} " \
          f"{'ToolAgr':>7} {'MemAgr':>7} {'GVendi-gap':>11}"
    print(hdr)
    for it in range(steps):
        spec.eps = anneal(it, start=1e-1, end=1e-3, tau=8.0)      # coarse -> fine
        rho = anneal(it, start=1.0, end=0.2, tau=8.0)             # teacher-forced -> student
        roll = rollout(student, teacher, env, T=3, rho=rho, generator=gen)
        opt.zero_grad()
        loss, logs = specram_loss(student, teacher, roll, spec, lc)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        opt.step()
        if it % 4 == 0 or it == steps - 1:
            print(f"{it:>4} {logs['total']:>8.4f} {logs['spectral']:>9.4f} "
                  f"{logs['tool_kl']:>8.4f} {logs['mem_kl']:>8.4f} "
                  f"{logs['tool_agr']:>7.3f} {logs['mem_agr']:>7.3f} "
                  f"{gvendi_gap(teacher, student, x_eval, spec):>11.4f}")


if __name__ == "__main__":
    main()
