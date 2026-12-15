r"""Agent models.

``ToyAgent`` is a tiny stand-in for an agentic LLM recommender, used so the
package runs and the spectral math is verifiable end-to-end. To use SpecRA-M on
a real model, provide any ``nn.Module`` that satisfies the same contract:

    forward(x) -> dict with keys:
        "reason"  : reasoning/LM logits        [b, vocab]
        "tool"    : tool-selection logits       [b, n_tools]
        "mem"     : concatenated memory logits  [b, 4 + n_slots]
                    (first 4 = recall/write/evict/noop, rest = slot addressing)
        "mem_op"  : the 4-way memory-operation logits   [b, 4]
        "tool_op" : alias of "tool" used by the decision KL

    last_layer_keys(n_groups) -> list of lists of parameter names, each inner
        list being one "layer group" (the paper's last L layers) w.r.t. which the
        NTK is taken. See ``specram.integrations.hf`` for a real-model template.
"""
from __future__ import annotations
from typing import Dict, List

import torch
import torch.nn as nn

__all__ = ["ToyAgent"]


class ToyAgent(nn.Module):
    """Small MLP stand-in with reasoning / tool / memory heads."""

    def __init__(self, d_in: int = 12, d_h: int = 24, vocab: int = 10,
                 n_tools: int = 5, n_slots: int = 6, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.l1 = nn.Linear(d_in, d_h)
        self.l2 = nn.Linear(d_h, d_h)
        self.head_reason = nn.Linear(d_h, vocab)
        self.head_tool = nn.Linear(d_h, n_tools)
        self.head_mem_op = nn.Linear(d_h, 4)        # recall / write / evict / noop
        self.head_mem_addr = nn.Linear(d_h, n_slots)
        for p in self.parameters():
            with torch.no_grad():
                p.copy_(torch.randn(p.shape, generator=g) * 0.4)

    def trunk(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.l2(torch.tanh(self.l1(x))))

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.trunk(x)
        op, addr = self.head_mem_op(h), self.head_mem_addr(h)
        return {
            "reason": self.head_reason(h),
            "tool": self.head_tool(h),
            "mem": torch.cat([op, addr], dim=-1),
            "mem_op": op,
            "tool_op": self.head_tool(h),
        }

    def last_layer_keys(self, n_groups: int = 2) -> List[List[str]]:
        """Parameter-name groups standing in for the last L layers: the readout
        heads, then the last shared trunk linear."""
        groups = [
            ["head_reason.weight", "head_reason.bias",
             "head_tool.weight", "head_tool.bias",
             "head_mem_op.weight", "head_mem_op.bias",
             "head_mem_addr.weight", "head_mem_addr.bias"],
            ["l2.weight", "l2.bias"],
        ]
        return groups[:n_groups]
