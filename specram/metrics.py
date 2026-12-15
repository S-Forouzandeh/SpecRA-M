r"""Evaluation metrics reported in the paper (Section 4).

Policy fidelity at coupled states (teacher and student scored on the same state):

* ``decision_agreement``  -- ToolAgr / MemAgr: fraction of states where the
  student's arg-max decision equals the teacher's.
* ``state_overlap``       -- rollout-overlap / memory-overlap: fraction of
  student-chosen decisions that the teacher assigns probability above ``thr``
  (``1e-3`` in the paper). A diagnostic of state divergence.
* ``recall_iou``          -- RecallIoU: intersection-over-union of the slot sets
  the two agents recall, over states where both issue a RECALL.
* ``content_cos``         -- ContentCos: cosine similarity of the recalled
  content (mean of the recalled slot embeddings), over the same states.

Memory cost and quality:

* ``count_recalls``       -- #Rec: number of RECALL operations in an episode.
* ``recalled_tokens``     -- MemTok: tokens loaded into context by RECALLs.
* ``ndcg_at_k``           -- NDCG@k for a ranked list against relevant items.
* ``ndcg_per_ktok``       -- NDCG@10 per thousand recalled tokens.

Memory operations are indexed as in the rest of the package:
``0 = RECALL, 1 = WRITE, 2 = EVICT, 3 = NOOP``.
"""
from __future__ import annotations
import math
from typing import Iterable, Sequence, Set

import torch
import torch.nn.functional as F

__all__ = ["RECALL", "WRITE", "EVICT", "NOOP",
           "decision_agreement", "state_overlap", "recall_iou", "content_cos",
           "count_recalls", "recalled_tokens", "ndcg_at_k", "ndcg_per_ktok"]

RECALL, WRITE, EVICT, NOOP = 0, 1, 2, 3


def decision_agreement(teacher_logits: torch.Tensor,
                       student_logits: torch.Tensor) -> float:
    """ToolAgr / MemAgr: arg-max agreement at coupled states, in [0, 1]."""
    return (teacher_logits.argmax(-1) == student_logits.argmax(-1)).double().mean().item()


def state_overlap(teacher_logits: torch.Tensor, student_choice: torch.Tensor,
                  thr: float = 1e-3) -> float:
    """Rollout-/memory-overlap: fraction of the student's chosen decisions
    (indices ``[b]``) to which the teacher assigns probability ``> thr``."""
    p_t = F.softmax(teacher_logits, dim=-1)
    p_chosen = p_t.gather(-1, student_choice.long().unsqueeze(-1)).squeeze(-1)
    return (p_chosen > thr).double().mean().item()


def _iou(a: Set[int], b: Set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def recall_iou(teacher_ops: torch.Tensor, student_ops: torch.Tensor,
               teacher_slots: Sequence[Iterable[int]],
               student_slots: Sequence[Iterable[int]]) -> float:
    """RecallIoU over states where *both* agents RECALL.

    ``*_ops`` are operation indices ``[n]``; ``*_slots[i]`` is the set of slot
    ids recalled at state ``i`` (top-k addressing). Returns ``nan`` if no state
    has a joint RECALL.
    """
    vals = [_iou(set(teacher_slots[i]), set(student_slots[i]))
            for i in range(len(teacher_ops))
            if int(teacher_ops[i]) == RECALL and int(student_ops[i]) == RECALL]
    return sum(vals) / len(vals) if vals else float("nan")


def content_cos(teacher_ops: torch.Tensor, student_ops: torch.Tensor,
                store: torch.Tensor,
                teacher_slots: Sequence[Iterable[int]],
                student_slots: Sequence[Iterable[int]]) -> float:
    """ContentCos over states where both agents RECALL: cosine similarity of the
    mean embedding of the recalled slots. ``store`` is ``[n, n_slots, d]`` (the
    shared store at each coupled state) or ``[n_slots, d]``."""
    vals = []
    for i in range(len(teacher_ops)):
        if int(teacher_ops[i]) != RECALL or int(student_ops[i]) != RECALL:
            continue
        S = store[i] if store.dim() == 3 else store
        ts, ss = list(teacher_slots[i]), list(student_slots[i])
        if not ts or not ss:
            continue
        ct, cs = S[ts].mean(0), S[ss].mean(0)
        vals.append(F.cosine_similarity(ct, cs, dim=0, eps=1e-12).item())
    return sum(vals) / len(vals) if vals else float("nan")


def count_recalls(ops: Iterable[int]) -> int:
    """#Rec: number of RECALL operations over the whole episode."""
    return sum(1 for o in ops if int(o) == RECALL)


def recalled_tokens(ops: Iterable[int], tokens_per_recall: Iterable[int]) -> int:
    """MemTok: total tokens loaded by RECALLs (``tokens_per_recall[i]`` is the
    token length of the content recalled at step ``i``; ignored otherwise)."""
    return sum(int(c) for o, c in zip(ops, tokens_per_recall) if int(o) == RECALL)


def ndcg_at_k(ranked: Sequence, relevant: Set, k: int = 10) -> float:
    """Binary-relevance NDCG@k."""
    dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(ranked[:k]) if item in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def ndcg_per_ktok(ndcg: float, memtok: float) -> float:
    """NDCG@10 per thousand recalled tokens (``nan`` if no tokens were recalled)."""
    return ndcg / (memtok / 1000.0) if memtok > 0 else float("nan")
