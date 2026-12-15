# SpecRA-M

Reference implementation of **Distilling What an Agent Remembers: Memory-Policy Transfer for Compressing Agentic LLM Recommenders** (AAAI-27).

SpecRA-M compresses an agentic LLM recommender by matching the *geometry of how it learns* rather than only its outputs. For each decision channel — **reasoning**, **tool/action**, and **episodic memory** — it aligns the student's per-step empirical **Neural Tangent Kernel (NTK) spectrum** to the teacher's via a **debiased Sinkhorn divergence**, while matching the discrete tool/memory operations with a decision KL, all under an **on-policy rollout**. The memory channel — distilling *what an agent recalls, stores, and forgets* — is the headline contribution.

This repository is a clean, dependency-light reference implementation of the method's algorithmic core. The spectral machinery is production-faithful; the LLM, tools, and episodic store are small stand-ins so the package runs and the math is verifiable out of the box.

```
L_total = L_KD
        + λ · Σ_{t,ℓ} α^{(t,ℓ)} · ( L_align^{LM} + γ_a L_align^{tool} + γ_m L_align^{mem} )
        + β_a · Σ_t L_tool  +  β_m · Σ_t L_mem
```

## Highlights

- **Empirical NTK exactly as in the paper (Eq. 2).** The per-step kernel is the `b×b`
  **cosine-normalised Frobenius Gram of the full per-example logit Jacobians**
  `∇_θ f` — unit diagonal, `tr Θ = b` — not a scalar reduction (`specram.ntk`).
- **Matrix-free operator (Eq. 3).** `Θ v` is a vector–Jacobian product followed by a
  Jacobian–vector product, summed over output directions (exact one-hot contraction for
  small vocabularies, random Rademacher projections for large ones); the Jacobian is never
  materialised. Verified to equal the explicit Gram.
- **Block stochastic Lanczos quadrature** for the NTK spectral measure (`specram.lanczos`):
  `m` probes carried as one block and advanced by block matvecs, written functionally so it
  is differentiable.
- **Debiased Sinkhorn divergence** on the eigenvalue line (`specram.sinkhorn`): symmetric,
  non-negative, zero iff the spectra coincide.
- **On-policy rollout with `ε`- and `ρ`-annealing** (`anneal`): coarse→fine spectral
  alignment and teacher-forced→student-driven rollouts.
- **G-Vendi** diversity and the teacher–student gap that the analysis bounds (`specram.gvendi`).
- **Two interchangeable spectrum backends**, verified to agree: `exact` (form the Gram +
  `eigvalsh`) and `slq` (block Lanczos, the scalable path).

## Install

```bash
git clone https://github.com/GITHUB_USER/specram-m.git
cd specram-m
pip install -e .            # add ".[dev]" for tests, ".[hf]" for the HF adapter
```

PyTorch ≥ 2.0 is required (CPU is fine for the toy demo).

## Quickstart

```python
import torch
from specram import ToyAgent, ToyEpisodicEnv, SpecCfg, LossCfg, rollout, specram_loss, anneal

torch.set_default_dtype(torch.float64)
teacher, student = ToyAgent(d_h=40, seed=1), ToyAgent(d_h=24, seed=2)
for p in teacher.parameters():
    p.requires_grad_(False)

env  = ToyEpisodicEnv(b=8, seed=7)
spec = SpecCfg(backend="exact")          # or "slq" for the scalable estimator
lc   = LossCfg()                         # defaults follow the paper's operating point
opt  = torch.optim.Adam(student.parameters(), lr=5e-3)

gen  = torch.Generator().manual_seed(0)
rho  = anneal(step=0, start=1.0, end=0.2, tau=8.0)     # teacher-forced early on
roll = rollout(student, teacher, env, T=3, rho=rho, generator=gen)
loss, logs = specram_loss(student, teacher, roll, spec, lc)
loss.backward(); opt.step()
print(logs)   # total / kd / spectral / tool_kl / mem_kl / overlaps / ToolAgr / MemAgr
```

Full training loop and the memory metrics at coupled states:

```bash
python examples/train_toy.py
python examples/eval_memory_metrics.py   # MemAgr, overlap, RecallIoU, ContentCos, #Rec, MemTok
```

## Using a real model

Provide any `nn.Module` whose `forward(x)` returns the channel logit dict
(`reason`, `tool`, `mem`, `mem_op`, `tool_op`) and whose `last_layer_keys(n_groups)`
lists the parameter-name groups of the last *L* transformer blocks. The NTK,
Sinkhorn alignment, decision KLs, curriculum, and objective are then unchanged.
`specram/integrations/hf.py` is a reference adapter (template) for a HuggingFace
causal-LM with tool/memory read-out heads — adjust the block-naming regex to your
checkpoint. At LLM scale use `backend="slq"` (matrix-free) and, for large
vocabularies, set `SpecCfg.n_proj` to trade exactness for a cheaper output
contraction.

## API

| Area | Symbols |
|---|---|
| NTK & spectrum | `channel_logits`, `cosine_normalize`, `ntk_gram`, `ntk_gram_diff`, `ntk_matvec`, `block_lanczos`, `tridiag_eigh_batched`, `slq_spectral_measure` |
| Diversity | `gvendi`, `gvendi_from_measure` |
| Alignment | `sinkhorn_divergence`, `spectral_measure`, `slq_measure` |
| Channels | `SpecCfg`, `channel_spectrum`, `channel_align_loss`, `decision_kl`, `curriculum_weights` |
| Objective | `LossCfg`, `Rollout`, `rollout`, `specram_loss`, `anneal` |
| Metrics | `decision_agreement` (ToolAgr/MemAgr), `state_overlap`, `recall_iou`, `content_cos`, `count_recalls`, `recalled_tokens`, `ndcg_at_k`, `ndcg_per_ktok` |
| Toy components | `ToyAgent`, `ToyEpisodicEnv` |

## Repository layout

```
specram/
  ntk.py          empirical NTK (Eq. 2): full-Jacobian cosine Gram, JVP/VJP matvec
  lanczos.py      block Lanczos + stochastic Lanczos quadrature
  gvendi.py       G-Vendi diversity score
  sinkhorn.py     debiased Sinkhorn divergence + spectral measures
  channels.py     per-channel spectrum, alignment loss, decision KL, curriculum
  objective.py    on-policy rollout + full SpecRA-M loss + ε/ρ schedules
  metrics.py      ToolAgr/MemAgr, overlaps, RecallIoU, ContentCos, #Rec, MemTok, NDCG
  agents.py       ToyAgent + the agent interface contract
  envs.py         ToyEpisodicEnv + the env contract
  integrations/   reference adapters (HuggingFace causal-LM template)
examples/         train_toy.py, eval_memory_metrics.py
tests/            test_core.py
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite checks: the Eq. (2) cosine-normalised full-Jacobian NTK (unit diagonal,
`tr = b`, and agreement with the explicit Frobenius contraction), the JVP/VJP
matvec against the explicit Gram (single vector and block), the random-projection
estimator, block-SLQ-vs-exact G-Vendi, the Sinkhorn debiasing/symmetry, the
annealing schedule, gradient flow through both backends, that a short training
run reduces the objective, and the evaluation metrics.

## Notes on the reference scale

At toy scale the differentiable spectrum forms the (autograd) Gram exactly; the
matrix-free VJP/JVP operator is used for the frozen teacher and is verified to
equal it. Because the toy read-out heads are linear maps of a shared trunk, the
head-only NTK is the same across channels (the `C` factor cancels under cosine
normalisation) — the trunk group discriminates the channels, and the objective
uses both. On a real transformer the last-layer blocks are nonlinear and the
channels' kernels differ. The toy agent/environment exist so the package runs and
the spectral math is verifiable; they are **not** a benchmark or a reproduction of
the paper's reported numbers.

## Scope of this release

Included: the full SpecRA-M objective (three-channel empirical NTK, block SLQ,
debiased Sinkhorn alignment, curriculum, decision KLs, on-policy rollout with
annealing), the G-Vendi diversity score, and every evaluation metric used in the
paper, with tests.

Not included: the recommendation datasets (MovieLens-25M, Amazon-Books, Yelp,
Steam are public and must be obtained from their original sources), the
multi-session episodic split, the trained teacher checkpoints and memory traces,
and the baseline implementations.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`):

```bibtex
@inproceedings{forouzandeh2027specram,
  title     = {Distilling What an Agent Remembers: Memory-Policy Transfer for
               Compressing Agentic LLM Recommenders},
  author    = {Forouzandeh, Saman and Berahmand, Kamal and Tamang, Lakpa and Jalili, Mahdi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
