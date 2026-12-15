## no_context=True: every conditional ignores the values of the other variables (product model learned by the
## same surrogate), whatever the mask; no_context=False: the context matters.
import torch
from utils.rl_eda_utils import RL_EDA_generator


def _gen(no_context):
    torch.manual_seed(0)
    return RL_EDA_generator((2, 5, 8), 16, 5, numberHiddenLayersG=1, device="cpu", cat_sizes=[2] * 8,
                            activation="relu", no_context=no_context)


def test_no_context_ignores_context():
    torch.manual_seed(1)
    x1 = torch.randint(0, 2, (2, 5, 8)).float()
    x2 = 1 - x1
    full = torch.ones(2, 5, 8, 8)
    empty = torch.zeros(2, 5, 8, 8)
    g = _gen(True)
    p1, p2, p0 = g(x1, full), g(x2, full), g(x1, empty)
    assert torch.allclose(p1, p2) and torch.allclose(p1, p0)
    g = _gen(False)
    assert not torch.allclose(g(x1, full), g(x2, full))
