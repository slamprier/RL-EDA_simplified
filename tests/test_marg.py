## Marginal consistency term (est=marg): zero for the conditionals of a true joint (mixture of products, exact Bayes),
## positive for an order-inconsistent model, and gradient only through the poor side.
import types
import torch
from eda_strategies.RL_EDA import RL_EDA


class MixtureGen(torch.nn.Module):
    """Exact conditionals pi(x_k | x_ctx) of p(x) = sum_z w_z prod_k Bern(x_k; p_zk); mask[..., w, k] = 1 <=> w in the
    context of k (convention of the generator, cf. OrderGenerator.get_order)."""
    def __init__(self, N, M=3, inconsistent=0.0):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.logw = torch.nn.Parameter(torch.randn(M, generator=g))
        self.logit = torch.nn.Parameter(2 * torch.randn(M, N, generator=g))
        self.inconsistent = inconsistent

    def forward(self, x, mask):
        p = torch.sigmoid(self.logit)                                        # M x N
        ll = x.unsqueeze(-2) * torch.log(p) + (1 - x.unsqueeze(-2)) * torch.log(1 - p)   # R x L x M x N
        ctx_ll = torch.einsum("rlmn,rlnk->rlkm", ll, mask.float())          # R x L x N(k) x M
        post = torch.softmax(torch.log_softmax(self.logw, 0) + ctx_ll, dim=-1)
        p1 = (post * p.t().unsqueeze(0).unsqueeze(0)).sum(-1)                # R x L x N
        p1 = p1 + self.inconsistent * mask.float().sum(-2) / x.size(-1) * (0.5 - p1)   # context-size dependent bias
        return torch.stack([1 - p1, p1], dim=-1)


def run(gen, x):
    obj = types.SimpleNamespace(generator=gen, clip_probas=lambda p: p)
    return RL_EDA.marg_consistency(obj, x)


def test_marg_zero_for_true_joint():
    torch.manual_seed(1)
    x = torch.randint(0, 2, (3, 5, 12)).float()
    v = run(MixtureGen(12), x)
    assert v.abs().max() < 1e-5, v


def test_marg_positive_for_inconsistent_model_and_grad():
    torch.manual_seed(1)
    x = torch.randint(0, 2, (3, 5, 12)).float()
    gen = MixtureGen(12, inconsistent=0.8)
    v = run(gen, x)
    assert (v > 1e-4).all(), v
    v.mean().backward()
    assert gen.logit.grad is not None and gen.logit.grad.abs().sum() > 0


def run_pair(gen, x):
    obj = types.SimpleNamespace(generator=gen, clip_probas=lambda p: p, log_or_gap=RL_EDA.log_or_gap)
    return RL_EDA.pair_consistency(obj, x)


def test_pair_zero_for_true_joint_with_interactions():
    torch.manual_seed(2)
    x = torch.randint(0, 2, (3, 5, 12)).float()
    m, o, r = run_pair(MixtureGen(12), x)
    assert m.abs().max() < 1e-5 and o.abs().max() < 1e-6, (m, o)
    assert (r > 1e-3).all(), r          # the mixture has real pair interactions, still consistent


def test_pair_positive_for_inconsistent_model():
    torch.manual_seed(2)
    x = torch.randint(0, 2, (3, 5, 12)).float()
    gen = MixtureGen(12, inconsistent=0.8)
    m, o, r = run_pair(gen, x)
    assert (m + o > 1e-4).all(), (m, o)
    (m + o).mean().backward()
    assert gen.logit.grad.abs().sum() > 0


def test_mask_convention_matches_generator():
    """mask[..., w, k] = 1 <=> w in the context of k (OrderGenerator.get_order)."""
    from utils.rl_eda_utils import OrderGenerator
    g = OrderGenerator.__new__(OrderGenerator)
    g.nb_runs, g.size_pop, g.N, g.device = 1, 1, 5, "cpu"
    g.A = torch.triu(torch.ones(1, 1, 5, 5), diagonal=1)
    order, mask = OrderGenerator.get_order(g)
    assert mask[0, 0, :, order[0, 0, 0]].sum() == 0          # first generated variable: empty context
    assert mask[0, 0, :, order[0, 0, -1]].sum() == 4         # last one sees the 4 others


def _cond_tables(J):
    """log pi(a=u | b=v) and log pi(b=v | a=u), both indexed [u, v], from a joint table J[u, v]."""
    return torch.log(J / J.sum(0, keepdim=True)), torch.log(J / J.sum(1, keepdim=True))


def test_log_or_gap_invariant_to_relabelling_and_zero_when_consistent():
    g = torch.Generator().manual_seed(1)
    for ca, cb in [(2, 2), (3, 4), (5, 3)]:
        J1 = torch.rand(ca, cb, generator=g, dtype=torch.float64) + 0.1
        J2 = torch.rand(ca, cb, generator=g, dtype=torch.float64) + 0.1
        la, _ = _cond_tables(J1)
        _, lb = _cond_tables(J2)
        o, r = RL_EDA.log_or_gap(la, lb)
        pu, pv = torch.randperm(ca, generator=g), torch.randperm(cb, generator=g)
        o2, r2 = RL_EDA.log_or_gap(la[pu][:, pv], lb[pu][:, pv])
        assert torch.allclose(o, o2) and torch.allclose(r, r2)
        # average over all reference modalities of the squared log OR gap
        D = la - lb
        tot = 0.0
        for u0 in range(ca):
            for v0 in range(cb):
                d = D - D[u0:u0 + 1, :] - D[:, v0:v0 + 1] + D[u0, v0]
                tot += (d ** 2).sum()
        assert torch.allclose(o, tot / (ca * cb) / ((ca - 1) * (cb - 1)))
        la1, lb1 = _cond_tables(J1)
        assert RL_EDA.log_or_gap(la1, lb1)[0] < 1e-20


def test_log_or_gap_binary_is_squared_lor_gap():
    J1 = torch.tensor([[0.4, 0.1], [0.2, 0.3]], dtype=torch.float64)
    J2 = torch.tensor([[0.1, 0.3], [0.3, 0.3]], dtype=torch.float64)
    lor = lambda J: torch.log(J[0, 0] * J[1, 1] / (J[0, 1] * J[1, 0]))
    la, _ = _cond_tables(J1)
    _, lb = _cond_tables(J2)
    o, r = RL_EDA.log_or_gap(la, lb)
    assert torch.allclose(o, (lor(J1) - lor(J2)) ** 2)
    assert torch.allclose(r, 0.5 * (lor(J1).abs() + lor(J2).abs()))


def test_log_or_gap_rel_scale_invariant_and_up_moves_weak_side_only():
    J1 = torch.tensor([[0.4, 0.1], [0.2, 0.3]], dtype=torch.float64)
    J2 = torch.tensor([[0.1, 0.3], [0.3, 0.3]], dtype=torch.float64)
    la, _ = _cond_tables(J1)
    _, lb = _cond_tables(J2)
    lor = lambda J: torch.log(J[0, 0] * J[1, 1] / (J[0, 1] * J[1, 0]))
    o, _ = RL_EDA.log_or_gap(la, lb, "rel", 0.0)
    assert torch.allclose(o, (lor(J1) - lor(J2)) ** 2 / (lor(J1) ** 2 + lor(J2) ** 2))
    o2, _ = RL_EDA.log_or_gap(3 * la, 3 * lb, "rel", 0.0)       # scaling both interactions: unchanged
    assert torch.allclose(o, o2)
    oa, _ = RL_EDA.log_or_gap(3 * la, 3 * lb, "abs")             # abs: quadratic in the scale
    assert torch.allclose(oa, 9 * RL_EDA.log_or_gap(la, lb, "abs")[0])
    la_ = la.clone().requires_grad_(True)
    lb_ = lb.clone().requires_grad_(True)
    ou, _ = RL_EDA.log_or_gap(la_, lb_, "up")
    assert torch.allclose(ou, (lor(J1) - lor(J2)) ** 2)
    ou.backward()
    strong_a = lor(J1).abs() >= lor(J2).abs()
    assert (la_.grad.abs().sum() == 0) == bool(strong_a) and (lb_.grad.abs().sum() == 0) == (not bool(strong_a))


def test_pair_ctx_gen_uses_generation_order():
    torch.manual_seed(3)
    R, L, N = 3, 5, 12
    x = torch.randint(0, 2, (R, L, N)).float()
    delta = torch.triu(torch.ones(N, N), diagonal=1).expand(R, L, N, N)   # mask[w, k] = 1 <=> w < k (order delta)
    obj = types.SimpleNamespace(generator=MixtureGen(N), clip_probas=lambda p: p, log_or_gap=RL_EDA.log_or_gap)
    m, o, r = RL_EDA.pair_consistency(obj, x, "abs", 0.01, delta)
    assert m.abs().max() < 1e-5 and o.abs().max() < 1e-6 and (r > 1e-3).all()
    # with the generation order delta, every context c is a prefix x_{<t}
    seen = []
    class Spy(MixtureGen):
        def forward(self, data, mask):
            seen.append(mask[..., :, 0].clone())          # mask[..., w, k] identical for all k here
            return super().forward(data, mask)
    obj.generator = Spy(N)
    RL_EDA.pair_consistency(obj, x, "abs", 0.01, delta)
    c = seen[0] > 0                                       # first forward: the context c alone, R x L x N
    t = c.sum(-1, keepdim=True)
    assert torch.equal(c, torch.arange(N).expand(R, L, N) < t)
