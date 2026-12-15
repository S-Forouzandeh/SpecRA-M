r"""Reference adapter: a HuggingFace causal-LM as a SpecRA-M agent.

This is a *template* to adapt to your architecture, not a tested component
(``transformers`` is an optional dependency: ``pip install specram-m[hf]``). It
shows the two things SpecRA-M needs from a real model:

  1. a ``forward`` that returns the channel logit dict at the decision position
     ("reason" from the LM head; "tool"/"mem" from small linear read-outs on the
     last hidden state), and
  2. ``last_layer_keys`` selecting the parameters of the last ``L`` transformer
     blocks (plus the read-out heads) as the NTK variables.

Block-naming differs across models (e.g. ``model.layers.{i}`` for LLaMA/Qwen,
``transformer.h.{i}`` for GPT-2/OPT), so adjust ``_block_param_names`` to match
``model.named_parameters()`` for your checkpoint.
"""
from __future__ import annotations
from typing import Dict, List

import torch
import torch.nn as nn


def _block_param_names(model: nn.Module, n_last_blocks: int) -> List[str]:
    """Heuristically collect parameter names of the last ``n_last_blocks``
    transformer blocks. Inspect ``model.named_parameters()`` and tighten the
    matched patterns for your architecture."""
    import re
    idx = {}
    pat = re.compile(r"(?:layers|h|block|blocks|encoder\.layer)\.(\d+)\.")
    for name, _ in model.named_parameters():
        m = pat.search(name)
        if m:
            idx.setdefault(int(m.group(1)), []).append(name)
    if not idx:
        raise RuntimeError("could not locate transformer blocks; adjust the regex "
                           "in _block_param_names for this architecture.")
    keep = sorted(idx)[-n_last_blocks:]
    names: List[str] = []
    for i in keep:
        names.extend(idx[i])
    return names


class HFCausalLMAgent(nn.Module):
    """Wrap a causal-LM with tool / memory read-out heads. Reference template."""

    def __init__(self, model_name: str, n_tools: int, n_slots: int,
                 n_last_blocks: int = 4, device: str = "cpu"):
        super().__init__()
        try:
            from transformers import AutoModelForCausalLM  # lazy optional dep
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install specram-m[hf] to use HFCausalLMAgent") from e
        self.lm = AutoModelForCausalLM.from_pretrained(
            model_name, output_hidden_states=True).to(device)
        d = self.lm.config.hidden_size
        self.head_tool = nn.Linear(d, n_tools).to(device)
        self.head_mem_op = nn.Linear(d, 4).to(device)
        self.head_mem_addr = nn.Linear(d, n_slots).to(device)
        self.n_last_blocks = n_last_blocks

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """``batch`` holds tokenised inputs (e.g. ``input_ids``, ``attention_mask``).
        Read-outs use the last token's final hidden state as the decision state."""
        out = self.lm(**batch)
        h_last = out.hidden_states[-1][:, -1, :]           # [b, d] decision position
        reason = out.logits[:, -1, :]                      # [b, vocab]
        op, addr = self.head_mem_op(h_last), self.head_mem_addr(h_last)
        return {
            "reason": reason,
            "tool": self.head_tool(h_last),
            "mem": torch.cat([op, addr], dim=-1),
            "mem_op": op,
            "tool_op": self.head_tool(h_last),
        }

    def last_layer_keys(self, n_groups: int = 2) -> List[List[str]]:
        """One group per read-out + the last transformer blocks. Tune to taste."""
        heads = ["head_tool.weight", "head_tool.bias",
                 "head_mem_op.weight", "head_mem_op.bias",
                 "head_mem_addr.weight", "head_mem_addr.bias"]
        blocks = ["lm." + n for n in _block_param_names(self.lm, self.n_last_blocks)]
        groups = [heads, blocks]
        return groups[:n_groups]
