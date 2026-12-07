"""Quick CPU checks of the RL-EDA variant options.

Run from the repository root:  python -m tests.test_variants
"""
import itertools
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eda_strategies.RL_EDA import RL_EDA, GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS
from environment.nk import getTensorInstances_NK, get_Score_trajectoriesNK_cuda

DEVICE = "cpu"


def make_strategy(N=8, lambda_=6, **kw):
    s = RL_EDA(N, lambda_, 1.0, DEVICE, 0, 16, 2, 0.001, 0.001, [2] * N, "relu", **kw)
    s.reset_learned_parameters(3)
    return s


def test_advantages():
    s = make_strategy(lambda_=6, adv="ties")
    U = torch.tensor(np.linspace(-1, 1, 6))
    # one run without ties, one run with ties (positions 1-3 tied, 4-5 tied), one run fully tied
    scores = torch.tensor([[0., 1., 2., 3., 4., 5.],
                           [0., 1., 1., 1., 4., 4.],
                           [2., 2., 2., 2., 2., 2.]])
    a = s.compute_advantages(scores)
    assert torch.allclose(a[0], U)
    assert torch.allclose(a[1, 1:4], U[1:4].mean().expand(3))
    assert torch.allclose(a[1, 4:6], U[4:6].mean().expand(2))
    assert torch.allclose(a[2], torch.zeros(6, dtype=a.dtype), atol=1e-12)
    assert torch.allclose(a.sum(1), U.sum().expand(3).to(a.dtype), atol=1e-12)  # sum independent of ties

    s.adv = "ties_pos"
    a = s.compute_advantages(scores)
    Up = U.clamp(min=0)
    assert (a >= 0).all()
    assert torch.allclose(a[0], Up)
    assert torch.allclose(a[2], Up.mean().expand(6))

    s.adv = "old"
    a = s.compute_advantages(scores)
    assert torch.allclose(a, U.expand(3, 6))
    print("advantages: OK")


def test_identity_order():
    s = make_strategy(N=5, gen_order="delta")
    order, mask = s.get_generation_order()
    assert (order == torch.arange(5)).all()
    # mask[u, v] = 1 iff u is generated before v
    expected = torch.triu(torch.ones(5, 5), diagonal=1)
    assert (mask == expected).all()
    print("identity order: OK")


def test_train_hidden():
    n_params = {}
    for th in (True, False, "input", "false"):
        for sp in (True, False):
            s = RL_EDA(8, 6, 1.0, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "relu", train_hidden=th, share_params=sp)
            s.reset_learned_parameters(3)
            n_params[(th, sp)] = len(list(s.generator.parameters()))
    # output layer only (weight + bias) / input + output / input + 1 hidden + output layers
    for sp in (True, False):
        assert n_params[(False, sp)] == 2 and n_params[("false", sp)] == 2, n_params
        assert n_params[("input", sp)] == 4 and n_params[(True, sp)] == 6, n_params
    print("train_hidden: OK", n_params)


def test_generation_training_consistency():
    """The probabilities computed during sequential generation must equal those recomputed in one pass during training
    with the generation masks (both forward paths of the generator), with and without shared parameters."""
    for share in (True, False):
        torch.manual_seed(0)
        s = RL_EDA(8, 6, 1.0, DEVICE, 1, 16, 2, 0.001, 0.001, [3] * 8, "Tanh", share_params=share)
        s.reset_learned_parameters(3)
        with torch.no_grad():
            pop = torch.zeros((3, 6, 8))
            order, dag = s.orderGenerator.get_order()
            mask = dag.long()
            gen_probas = torch.zeros((3, 6, 8, 3))
            for i in range(8):
                v = order[:, :, i]
                dag_input = mask.gather(3, v.unsqueeze(2).unsqueeze(3).repeat(1, 1, 8, 1))
                p = s.generator(pop, dag_input.squeeze(), v)
                gen_probas.scatter_(2, v.unsqueeze(2).unsqueeze(3).repeat(1, 1, 1, 3), p.unsqueeze(2))
                x = torch.distributions.Categorical(p).sample().float()
                pop.scatter_(2, v.unsqueeze(2), x.unsqueeze(2))
            train_probas = s.generator(pop, mask)
        assert torch.allclose(gen_probas, train_probas, atol=1e-5), share
        n = len(list(s.generator.parameters()))
        print("generation/training consistency (share_params=%s, %d parameter tensors): OK" % (share, n))


def test_binary_encodings():
    """Binary variables with the paper's input encoding (1 input x*mask*2-1, unknown -> -1) and / or sigmoid output:
    probabilities sum to 1, generation and training paths agree, input sizes are n (paper) or 2n (onehot)."""
    for enc, out, share in itertools.product(("onehot", "paper"), ("softmax", "sigmoid"), (True, False)):
        torch.manual_seed(0)
        s = RL_EDA(8, 6, 1.0, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "Tanh", share_params=share,
                   train_hidden="input", input_encoding=enc, binary_output=out)
        s.reset_learned_parameters(3)
        w_in = s.generator.list_input_layer[0].weight
        assert w_in.shape[-2] == (8 if enc == "paper" else 16), (enc, w_in.shape)
        assert s.generator.output_layer.weight.shape[-1] == ((1 if out == "sigmoid" else 2) * (8 if share else 1)), \
            (out, share, s.generator.output_layer.weight.shape)
        with torch.no_grad():
            pop = torch.zeros((3, 6, 8))
            order, dag = s.orderGenerator.get_order()
            mask = dag.long()
            gen_probas = torch.zeros((3, 6, 8, 2))
            for i in range(8):
                v = order[:, :, i]
                dag_input = mask.gather(3, v.unsqueeze(2).unsqueeze(3).repeat(1, 1, 8, 1))
                p = s.generator(pop, dag_input.squeeze(), v)
                gen_probas.scatter_(2, v.unsqueeze(2).unsqueeze(3).repeat(1, 1, 1, 2), p.unsqueeze(2))
                x = torch.distributions.Categorical(p).sample().float()
                pop.scatter_(2, v.unsqueeze(2), x.unsqueeze(2))
            train_probas = s.generator(pop, mask)
        assert torch.allclose(train_probas.sum(-1), torch.ones(1)), (enc, out)
        assert torch.allclose(gen_probas, train_probas, atol=1e-5), (enc, out, share)
        if enc == "paper":   # an unknown variable is encoded like a known 0
            m = torch.zeros((3, 6, 8, 8), dtype=torch.long)
            with torch.no_grad():
                a = s.generator(torch.zeros((3, 6, 8)), m)           # empty contexts
                b = s.generator(torch.zeros((3, 6, 8)), m + 1 - torch.eye(8, dtype=torch.long))   # all others known = 0
            assert torch.allclose(a, b), "paper encoding: unknown must equal known 0"
    print("binary encodings (onehot / paper) x outputs (softmax / sigmoid) x share_params: OK")


def test_ratio_train_is_one_at_start():
    """With the same-context ratio, ratios and KLs computed in the training context are 1 / 0 before the first step."""
    torch.manual_seed(0)
    s = make_strategy(N=8, lambda_=6)
    pop = s.sample_solutions().squeeze(3)
    _, train_mask = s.orderGenerator.get_order()
    p_new = s.clip_probas(s.generator(pop, train_mask))
    import copy
    old = copy.deepcopy(s.generator)
    p_old = s.clip_probas(old(pop, train_mask))
    assert torch.allclose(p_new, p_old)
    # whereas the cross-context ratio of the original code is not 1
    p_gen = s.clip_probas(s.generator(pop, s.mask_gen))
    tgt = pop.unsqueeze(3).long()
    r_cross = p_new.gather(3, tgt) / p_gen.gather(3, tgt)
    print("same-context ratio = 1 at start: OK  (cross-context ratio range: %.3f - %.3f)" % (r_cross.min(), r_cross.max()))


def test_model_diagnostics():
    # all keys present, finite; for a model that ignores its inputs (zero input weights), the variables are
    # independent: TC ~ 0 (up to the sampling noise of the marginals), ctx_use = 0, order_kl = 0
    import math
    from utils.result_logger import DIAG_COLS
    for share in (True, False):
        s = RL_EDA(8, 6, 1.0, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "Tanh", share_params=share, diagnostics=True)
        s.reset_learned_parameters(3)
        best = torch.randint(0, 2, (3, 8)).float().to(DEVICE)
        d = s.order_diagnostics(best=best)
        sc = torch.rand(3, 6).to(DEVICE)
        sol = s.sample_solutions()
        s.log_update = True
        s.updateDistribution(sol, sc)
        d.update(s.last_update_diag)
        assert set(DIAG_COLS) == set(d), set(DIAG_COLS) ^ set(d)
        for k, v in d.items():
            assert v.shape == (3,) and np.all(np.isfinite(v)), (k, v)
        assert np.all(d["H_cond"] <= math.log(2) + 1e-6) and np.all(d["TC"] > -1e-3)
        with torch.no_grad():
            for lay in s.generator.list_input_layer:
                lay.weight.zero_()
        d = s.order_diagnostics()
        assert np.allclose(d["ctx_use"], 0, atol=1e-5) and np.allclose(d["order_kl"], 0, atol=1e-4), d
        assert np.all(np.abs(d["TC"]) < 0.02), d["TC"]
    print("model diagnostics: OK")


def test_adaptive_beta():
    # PPO-KL rule per run: tiny target -> beta doubled, huge target -> halved, clamped; fixed mode untouched
    for kl in ("full_cross", "full_train"):
        for target, expected in ((1e-9, 2.0), (1e3, 0.5)):
            s = make_strategy(N=8, lambda_=6, kl=kl, beta_mode="adaptive", kl_target=target)
            s.updateDistribution(s.sample_solutions(), torch.rand(3, 6).to(DEVICE))
            assert np.allclose(s.current_beta(), expected), (kl, target, s.current_beta())
    s = make_strategy(N=8, lambda_=6, kl="full_cross", beta_mode="adaptive", kl_target=1e-9, beta_max=1.5)
    s.updateDistribution(s.sample_solutions(), torch.rand(3, 6).to(DEVICE))
    assert np.allclose(s.current_beta(), 1.5)
    print("adaptive beta: OK")


def smoke_all_combinations(budget=100, nb_train=2):
    import tempfile
    N, K, D, lambda_ = 32, 2, 2, 10
    tmp = tempfile.NamedTemporaryFile(suffix='.txt', delete=False).name
    nb_instances, nb_restarts = 1, 2
    vectorIndex_th = torch.tensor([D ** (K - i) for i in range(K + 1)], dtype=torch.float32)
    locus, contrib, _ = getTensorInstances_NK("instances/nk/%d/%d/" % (N, K), nb_instances, nb_restarts, lambda_, N, D, K, DEVICE)
    n = 0
    for g, t, a, su, kl, share in itertools.product(GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KLS, (True, False)):
        torch.manual_seed(0)
        s = RL_EDA(N, lambda_, 1.0, DEVICE, 0, 16, nb_train, 0.001, 0.001, [D] * N, "relu",
                   gen_order=g, train_order=t, adv=a, surrogate=su, kl=kl, share_params=share)
        scores = get_Score_trajectoriesNK_cuda(s, N, K, D, nb_instances, nb_restarts, budget, lambda_,
                                               vectorIndex_th, locus, contrib, DEVICE, False, tmp)
        assert all(math.isfinite(float(x)) for x in scores), (g, t, a, su, kl, scores)
        n += 1
    print("smoke test: %d combinations OK" % n)


if __name__ == "__main__":
    test_advantages()
    test_identity_order()
    test_train_hidden()
    test_binary_encodings()
    test_generation_training_consistency()
    test_ratio_train_is_one_at_start()
    test_model_diagnostics()
    test_adaptive_beta()
    smoke_all_combinations()
