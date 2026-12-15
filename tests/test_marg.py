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
    obj = types.SimpleNamespace(generator=gen, clip_probas=lambda p: p)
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
