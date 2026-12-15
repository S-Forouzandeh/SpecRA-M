#!/usr/bin/env python3
r"""Memory-policy fidelity and cost metrics at coupled states (toy scale).

    python examples/eval_memory_metrics.py

Rolls out the student, and at every visited state scores *both* agents on that
same state and the same store (coupled states, as in the paper). Reports
MemAgr, memory-overlap, RecallIoU, ContentCos, #Rec and MemTok for the student
and the teacher. The toy agents are untrained, so the numbers only demonstrate
the metric pipeline -- they are not the paper's results.
"""
import torch

from specram import (ToyAgent, ToyEpisodicEnv, decision_agreement, state_overlap,
                     recall_iou, content_cos, count_recalls, recalled_tokens)

torch.set_default_dtype(torch.float64)
TOP_K = 2   # slots loaded per RECALL (paper: top-4)


def topk_slots(addr_logits: torch.Tensor, k: int):
    return [set(row.topk(k).indices.tolist()) for row in addr_logits]


def main(T: int = 6, b: int = 16):
    teacher, student = ToyAgent(d_h=40, seed=1), ToyAgent(d_h=24, seed=2)
    env = ToyEpisodicEnv(b=b, seed=3)
    tok_len = torch.randint(20, 80, (env.n_slots,), generator=torch.Generator().manual_seed(0))

    s = env.reset()
    t_ops, s_ops, t_slots, s_slots, stores = [], [], [], [], []
    mem_agr = mem_ovl = 0.0
    for _ in range(T):
        with torch.no_grad():
            to, so = teacher(s), student(s)
        mem_agr += decision_agreement(to["mem_op"], so["mem_op"])
        mem_ovl += state_overlap(to["mem_op"], so["mem_op"].argmax(-1))
        t_ops.append(to["mem_op"].argmax(-1)); s_ops.append(so["mem_op"].argmax(-1))
        t_slots += topk_slots(to["mem"][:, 4:], TOP_K)
        s_slots += topk_slots(so["mem"][:, 4:], TOP_K)
        stores.append(env.store.clone())
        s = env.step(so["tool"].argmax(-1), so["mem_op"], so["mem"][:, 4:])   # student drives

    t_ops, s_ops = torch.cat(t_ops), torch.cat(s_ops)
    store = torch.cat(stores)                                   # [T*b, n_slots, d]
    # give the stores non-zero content so ContentCos is defined in the toy
    store = store + 0.1 * torch.randn(store.shape, generator=torch.Generator().manual_seed(1))

    def memtok(ops, slots):
        per_step = [int(sum(tok_len[j] for j in sl)) for sl in slots]
        return recalled_tokens(ops.tolist(), per_step)

    print(f"MemAgr        {mem_agr / T:.3f}")
    print(f"memory-overlap {mem_ovl / T:.3f}")
    print(f"RecallIoU     {recall_iou(t_ops, s_ops, t_slots, s_slots):.3f}")
    print(f"ContentCos    {content_cos(t_ops, s_ops, store, t_slots, s_slots):.3f}")
    print(f"#Rec  teacher {count_recalls(t_ops.tolist()):>4d}   student {count_recalls(s_ops.tolist()):>4d}")
    print(f"MemTok teacher {memtok(t_ops, t_slots):>5d}   student {memtok(s_ops, s_slots):>5d}")


if __name__ == "__main__":
    main()
