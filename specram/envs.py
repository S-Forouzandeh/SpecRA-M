r"""Environments.

``ToyEpisodicEnv`` is a minimal episodic environment with a slot memory store,
used so rollouts run end-to-end. Replace it with your real (recommendation)
environment satisfying the same contract:

    reset() -> states [b, d_in]
    step(tool_act [b], mem_op [b, 4], mem_addr [b, n_slots]) -> next states [b, d_in]
        applying recall / write / evict / noop to the per-environment store.
"""
from __future__ import annotations

import torch

__all__ = ["ToyEpisodicEnv"]


class ToyEpisodicEnv:
    """Minimal episodic environment with a per-environment slot memory store."""

    def __init__(self, b: int = 8, d_in: int = 12, n_slots: int = 6, seed: int = 0):
        self.b, self.d_in, self.n_slots = b, d_in, n_slots
        self.g = torch.Generator().manual_seed(seed)

    def reset(self) -> torch.Tensor:
        self.state = torch.randn(self.b, self.d_in, generator=self.g)
        self.store = torch.zeros(self.b, self.n_slots, self.d_in)
        return self.state

    def step(self, tool_act: torch.Tensor, mem_op: torch.Tensor,
             mem_addr: torch.Tensor) -> torch.Tensor:
        addr, op = mem_addr.argmax(-1), mem_op.argmax(-1)
        nxt = torch.tanh(self.state + 0.1 * tool_act.float().unsqueeze(-1))
        for i in range(self.b):
            if op[i] == 0:        # recall: blend the addressed slot into the state
                nxt[i] = 0.5 * nxt[i] + 0.5 * self.store[i, addr[i]]
            elif op[i] == 1:      # write
                self.store[i, addr[i]] = self.state[i]
            elif op[i] == 2:      # evict
                self.store[i, addr[i]] = 0.0
            # op == 3: noop
        self.state = nxt
        return self.state
