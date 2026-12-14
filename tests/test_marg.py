## Marginal consistency term (est=marg): zero for the conditionals of a true joint (mixture of products, exact Bayes),
## positive for an order-inconsistent model, and gradient only through the poor side.
import types
import torch
from eda_strategies.RL_EDA import RL_EDA


class MixtureGen(torch.nn.Module):
    """Exact conditionals pi(x_k | x_ctx) of p(x) = sum_z w_z prod_k Bern(x_k; p_zk); mask[..., k, :] = context of k."""
    def __init__(self, N, M=3, inconsistent=0.0):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.logw = torch.nn.Parameter(torch.randn(M, generator=g))
        self.logit = torch.nn.Parameter(2 * torch.randn(M, N, generator=g))
        self.inconsistent = inconsistent

    def forward(self, x, mask):
        p = torch.sigmoid(self.logit)                                        # M x N
        ll = x.unsqueeze(-2) * torch.log(p) + (1 - x.unsqueeze(-2)) * torch.log(1 - p)   # R x L x M x N
        ctx_ll = torch.einsum("rlmn,rlkn->rlkm", ll, mask.float())          # R x L x N(k) x M
        post = torch.softmax(torch.log_softmax(self.logw, 0) + ctx_ll, dim=-1)
        p1 = (post * p.t().unsqueeze(0).unsqueeze(0)).sum(-1)                # R x L x N
        p1 = p1 + self.inconsistent * mask.float().sum(-1) / x.size(-1) * (0.5 - p1)   # context-size dependent bias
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
