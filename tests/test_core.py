r"""Correctness tests for the SpecRA-M core (run with ``pytest``)."""
import torch
import pytest

from specram import (ToyAgent, ToyEpisodicEnv, SpecCfg, LossCfg, rollout,
                     specram_loss, channel_spectrum, channel_align_loss,
                     channel_logits, ntk_gram, ntk_matvec,
                     slq_spectral_measure, gvendi, gvendi_from_measure,
                     sinkhorn_divergence, spectral_measure, anneal)

torch.set_default_dtype(torch.float64)   # tight tolerances for the spectral checks
B, DIN = 8, 12


@pytest.fixture
def x():
    torch.manual_seed(0)
    return torch.randn(B, DIN)


def test_ntk_is_cosine_normalized_full_jacobian(x):
    """Eq. (2): the Gram has unit diagonal and trace b, and equals the explicit
    Frobenius contraction of the full per-example logit Jacobians."""
    from torch.func import jacrev
    model = ToyAgent(seed=1)
    keys = model.last_layer_keys(1)[0]
    f, td = channel_logits(model, keys, x, "mem")
    K = ntk_gram(f, td, B)
    assert torch.allclose(K.diagonal(), torch.ones(B), atol=1e-9)
    assert abs(float(K.diagonal().sum()) - B) < 1e-7
    assert torch.allclose(K, K.t(), atol=1e-10)
    # reference: cosine-normalised einsum over the full logit Jacobian
    J = jacrev(f)(td)
    C = next(iter(J.values())).shape[1]
    Jf = torch.cat([j.reshape(B, C, -1) for j in J.values()], dim=-1)
    Ku = torch.einsum("icp,jcp->ij", Jf, Jf)
    d = Ku.diagonal().sqrt()
    assert torch.allclose(K, Ku / (d[:, None] * d[None, :]), atol=1e-10)


def test_ntk_matvec_matches_explicit_gram(x):
    """The matrix-free VJP/JVP operator equals the explicitly formed Gram, for a
    single vector and for a block of vectors."""
    model = ToyAgent(seed=1)
    keys = model.last_layer_keys(1)[0]
    f, td = channel_logits(model, keys, x, "reason")
    K = ntk_gram(f, td, B)
    matvec = ntk_matvec(f, td, B)
    v = torch.randn(B)
    assert (matvec(v) - K @ v).norm() / (K @ v).norm() < 1e-8
    V = torch.randn(B, 3)
    assert (matvec(V) - K @ V).norm() / (K @ V).norm() < 1e-8


def test_random_projection_matvec_is_unbiased(x):
    """Random output projections give an unbiased estimate of the exact operator."""
    model = ToyAgent(seed=1)
    keys = model.last_layer_keys(1)[0]
    f, td = channel_logits(model, keys, x, "reason")
    K = ntk_gram(f, td, B)
    mv = ntk_matvec(f, td, B, n_proj=128,
                    generator=torch.Generator().manual_seed(0))
    v = torch.randn(B)
    assert (mv(v) - K @ v).norm() / (K @ v).norm() < 0.15


def test_block_slq_matches_exact_gvendi(x):
    """Block-SLQ (matrix-free) G-Vendi agrees with the exact eigenvalue value."""
    model = ToyAgent(seed=1)
    keys = model.last_layer_keys(1)[0]
    f, td = channel_logits(model, keys, x, "reason")
    K = ntk_gram(f, td, B)
    matvec = ntk_matvec(f, td, B)
    gv_exact = gvendi(torch.linalg.eigvalsh(K))
    nodes, w = slq_spectral_measure(matvec, B, k=B, m=16,
                                    generator=torch.Generator().manual_seed(3))
    assert abs(float(w.detach().sum()) - 1.0) < 1e-9
    gv_slq = gvendi_from_measure(nodes, w, dim=B)
    assert abs(float(gv_slq.detach()) - float(gv_exact)) / float(gv_exact) < 0.05


def test_sinkhorn_is_debiased_and_symmetric(x):
    """S(a,a)=0, S(a,b)>0, and S is symmetric up to convergence noise."""
    keys = ToyAgent(seed=1).last_layer_keys(1)[0]
    fa, tda = channel_logits(ToyAgent(seed=1), keys, x, "reason")
    fb, tdb = channel_logits(ToyAgent(seed=5), keys, x, "reason")
    a = spectral_measure(torch.linalg.eigvalsh(ntk_gram(fa, tda, B)))
    b = spectral_measure(torch.linalg.eigvalsh(ntk_gram(fb, tdb, B)))
    assert abs(float(sinkhorn_divergence(a, a, 0.05))) < 1e-6
    sab = float(sinkhorn_divergence(a, b, 0.05))
    sba = float(sinkhorn_divergence(b, a, 0.05))
    assert sab > 1e-5
    assert abs(sab - sba) < 1e-3


@pytest.mark.parametrize("backend", ["exact", "slq"])
def test_align_loss_backprops_to_student(x, backend):
    """The alignment loss produces gradients on the student parameters, via the
    trunk group (which -- unlike the linear readout heads -- discriminates
    channels)."""
    teacher, student = ToyAgent(seed=1), ToyAgent(seed=2)
    tk = teacher.last_layer_keys(2)[1]
    sk = student.last_layer_keys(2)[1]
    cfg = SpecCfg(backend=backend, m=4, k=B)
    loss = channel_align_loss(teacher, student, tk, sk, x, x, "mem", cfg)
    loss.backward()
    g = student.l2.weight.grad
    assert g is not None and g.norm() > 0


def test_anneal_schedule():
    """anneal() interpolates start->end monotonically."""
    assert abs(anneal(0, 1e-1, 1e-3, 8.0) - 1e-1) < 1e-12
    assert anneal(1000, 1e-1, 1e-3, 8.0) < 2e-3
    assert anneal(0, 1.0, 0.2, 8.0) > anneal(20, 1.0, 0.2, 8.0) > 0.2


def test_training_reduces_objective():
    """A short training run reduces the spectral term and the decision KLs."""
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    teacher, student = ToyAgent(d_h=40, seed=1), ToyAgent(d_h=24, seed=2)
    for p in teacher.parameters():
        p.requires_grad_(False)
    env = ToyEpisodicEnv(b=8, seed=7)
    spec, lc = SpecCfg(backend="exact"), LossCfg(n_groups=2)
    opt = torch.optim.Adam(student.parameters(), lr=5e-3)

    first, last = None, None
    for it in range(16):
        spec.eps = anneal(it, 1e-1, 1e-3, 8.0)
        rho = anneal(it, 1.0, 0.2, 8.0)
        roll = rollout(student, teacher, env, T=3, rho=rho, generator=gen)
        opt.zero_grad()
        loss, logs = specram_loss(student, teacher, roll, spec, lc)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
        opt.step()
        score = logs["spectral"] + logs["tool_kl"] + logs["mem_kl"]
        if first is None:
            first = score
        last = score
    assert last < first          # the objective decreases over the run


# ---------------------------------------------------------------- metrics
def test_memory_metrics():
    from specram import (recall_iou, content_cos, decision_agreement, state_overlap,
                         count_recalls, recalled_tokens, ndcg_at_k, ndcg_per_ktok)
    ops_t = torch.tensor([0, 0, 1, 0])
    ops_s = torch.tensor([0, 3, 1, 0])
    sl_t = [{0, 1}, {2}, set(), {3, 4}]
    sl_s = [{1, 2}, {2}, set(), {3, 4}]
    # joint RECALL at states 0 and 3: IoU 1/3 and 1
    assert abs(recall_iou(ops_t, ops_s, sl_t, sl_s) - (1 / 3 + 1) / 2) < 1e-12
    store = torch.eye(5)
    assert abs(content_cos(ops_t, ops_s, store, [{0}, {2}, set(), {3}],
                           [{0}, {2}, set(), {3}]) - 1.0) < 1e-12
    lt = torch.tensor([[5.0, 0.0], [0.0, 5.0]])
    assert decision_agreement(lt, lt) == 1.0
    assert state_overlap(torch.tensor([[0.0, -50.0]]), torch.tensor([1])) == 0.0
    assert count_recalls([0, 1, 0, 3]) == 2
    assert recalled_tokens([0, 1, 0], [10, 99, 5]) == 15
    assert ndcg_at_k(["a", "b"], {"a"}, k=10) == 1.0
    assert abs(ndcg_per_ktok(0.5, 2000) - 0.25) < 1e-12


def test_rollout_reports_overlap_and_agreement():
    teacher, student = ToyAgent(seed=1), ToyAgent(seed=2)
    roll = rollout(student, teacher, ToyEpisodicEnv(b=B, seed=0), T=3, rho=0.0,
                   generator=torch.Generator().manual_seed(0))
    for v in (roll.tool_overlap, roll.mem_overlap, roll.tool_agr, roll.mem_agr):
        assert 0.0 <= v <= 1.0
    # an agent always overlaps / agrees with itself
    self_roll = rollout(teacher, teacher, ToyEpisodicEnv(b=B, seed=0), T=3, rho=0.0,
                        generator=torch.Generator().manual_seed(0))
    assert self_roll.mem_agr == 1.0 and self_roll.mem_overlap == 1.0
