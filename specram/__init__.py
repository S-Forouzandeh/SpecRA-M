r"""SpecRA-M: spectral transfer of reasoning, tool, and memory policies.

A reference implementation of multi-channel spectral distillation for agentic
LLM recommenders. The student's per-step empirical-NTK spectra (reasoning, tool,
and episodic-memory channels; cosine-normalised full-Jacobian NTK, Eq. (2)) are
aligned to the teacher's via a debiased Sinkhorn divergence, with the discrete
tool/memory operations matched by a decision KL, under an on-policy rollout.

Public API
----------
NTK & spectrum   : channel_logits, cosine_normalize, ntk_gram, ntk_gram_diff,
                   ntk_matvec, block_lanczos, tridiag_eigh_batched,
                   slq_spectral_measure
Diversity        : gvendi, gvendi_from_measure
Alignment        : sinkhorn_divergence, spectral_measure, slq_measure
Channels         : SpecCfg, channel_spectrum, channel_align_loss, decision_kl,
                   curriculum_weights
Objective        : LossCfg, Rollout, rollout, kd_base_loss, specram_loss, anneal
Metrics          : decision_agreement, state_overlap, recall_iou, content_cos,
                   count_recalls, recalled_tokens, ndcg_at_k, ndcg_per_ktok
Toy components   : ToyAgent, ToyEpisodicEnv
"""
from .ntk import (channel_logits, cosine_normalize, ntk_gram, ntk_gram_diff,
                  ntk_matvec)
from .lanczos import block_lanczos, tridiag_eigh_batched, slq_spectral_measure
from .gvendi import gvendi, gvendi_from_measure
from .sinkhorn import sinkhorn_divergence, spectral_measure, slq_measure
from .channels import (SpecCfg, channel_spectrum, channel_align_loss,
                       decision_kl, curriculum_weights)
from .objective import LossCfg, Rollout, rollout, kd_base_loss, specram_loss, anneal
from .metrics import (decision_agreement, state_overlap, recall_iou, content_cos,
                      count_recalls, recalled_tokens, ndcg_at_k, ndcg_per_ktok)
from .agents import ToyAgent
from .envs import ToyEpisodicEnv

__version__ = "1.0.0"

__all__ = [
    "channel_logits", "cosine_normalize", "ntk_gram", "ntk_gram_diff", "ntk_matvec",
    "block_lanczos", "tridiag_eigh_batched", "slq_spectral_measure",
    "gvendi", "gvendi_from_measure",
    "sinkhorn_divergence", "spectral_measure", "slq_measure",
    "SpecCfg", "channel_spectrum", "channel_align_loss", "decision_kl", "curriculum_weights",
    "LossCfg", "Rollout", "rollout", "kd_base_loss", "specram_loss", "anneal",
    "decision_agreement", "state_overlap", "recall_iou", "content_cos",
    "count_recalls", "recalled_tokens", "ndcg_at_k", "ndcg_per_ktok",
    "ToyAgent", "ToyEpisodicEnv",
    "__version__",
]
