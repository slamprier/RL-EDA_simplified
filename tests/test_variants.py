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

from eda_strategies.RL_EDA import RL_EDA, GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, KL_CTX
from environment.nk import getTensorInstances_NK, get_Score_trajectoriesNK_cuda

DEVICE = "cpu"


def make_strategy(N=8, lambda_=6, **kw):
    s = RL_EDA(N, lambda_, DEVICE, 0, 16, 2, 0.001, 0.001, [2] * N, "relu", **kw)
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
            s = RL_EDA(8, 6, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "relu", train_hidden=th, share_params=sp)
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
        s = RL_EDA(8, 6, DEVICE, 1, 16, 2, 0.001, 0.001, [3] * 8, "Tanh", share_params=share)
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
    for enc, out, share in itertools.product(("onehot", "onehot01", "paper"), ("softmax", "sigmoid"), (True, False)):
        torch.manual_seed(0)
        s = RL_EDA(8, 6, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "Tanh", share_params=share,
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
    print("binary encodings (onehot / onehot01 / paper) x outputs (softmax / sigmoid) x share_params: OK")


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
        terms = [dict(), dict(beta=0.5, data="fresh", M=8, est="k1"), dict(data="fresh", M=4, ctx="train", mode="adaptive")]
        s = RL_EDA(8, 6, DEVICE, 1, 16, 2, 0.001, 0.001, [2] * 8, "Tanh", share_params=share, diagnostics=True,
                   kl_terms=terms)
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


def test_optimizers():
    # adam_keep: one optimizer kept across the updates (its step count accumulates); sgd with lr = 0: no change;
    # sgd: the step is proportional to the gradient, so a larger beta (KL gradient pulling back) gives a smaller move (lr small enough: lr x beta x KL curvature < 2)
    s = RL_EDA(8, 6, DEVICE, 1, 16, 3, 0.001, 0.01, [2] * 8, "Tanh", optimizer="adam_keep")
    s.reset_learned_parameters(3)
    for _ in range(2):
        s.updateDistribution(s.sample_solutions(), torch.rand(3, 6))
    steps = [st["step"] for st in s.kept_optimizer.state.values()]
    assert steps and all(float(x) == 6 for x in steps), steps
    s = RL_EDA(8, 6, DEVICE, 1, 16, 3, 0.001, 0.0, [2] * 8, "Tanh", optimizer="sgd")
    s.reset_learned_parameters(3)
    p0 = params(s).clone()
    s.updateDistribution(s.sample_solutions(), torch.rand(3, 6))
    assert torch.equal(p0, params(s))
    moves = []
    for beta in (0.1, 10.0):
        torch.manual_seed(0)
        s = RL_EDA(8, 6, DEVICE, 1, 16, 20, 0.001, 1.0, [2] * 8, "Tanh", optimizer="sgd", kl_terms=[dict(beta=beta)])
        s.reset_learned_parameters(3)
        p0 = params(s).clone()
        s.updateDistribution(s.sample_solutions(), torch.rand(3, 6))
        moves.append((params(s) - p0).norm().item())
    assert moves[1] < moves[0], moves
    print("optimizers adam_keep / sgd: OK  (sgd move with beta 0.1 / 10: %.3g / %.3g)" % tuple(moves))


def reference_full_cross_update(s, solutions, scores):
    """Update of the original code (surrogate ratio_gen, exact KL in the cross context, beta = 1), written out."""
    sorted_scores, idx = torch.sort(scores, dim=1)
    pop = solutions.squeeze(3).gather(1, idx.unsqueeze(2).repeat(1, 1, s.N))
    mask_gen = s.mask_gen.gather(1, idx.unsqueeze(2).unsqueeze(3).repeat(1, 1, s.N, s.N))
    adv = s.compute_advantages(sorted_scores)
    opt = torch.optim.Adam(list(s.generator.parameters()), lr=s.learning_rate, maximize=True)
    tgt = pop.unsqueeze(3).long()
    with torch.no_grad():
        P = s.clip_probas(s.generator(pop, mask_gen))
        pa = P.gather(3, tgt).squeeze(3)
    for _ in range(s.nb_train):
        opt.zero_grad()
        _, train_mask = s.orderGenerator.get_order()
        Q = s.clip_probas(s.generator(pop, train_mask))
        qa = Q.gather(3, tgt).squeeze(3)
        kl = torch.distributions.kl_divergence(torch.distributions.Categorical(probs=P),
                                               torch.distributions.Categorical(probs=Q))
        loss = torch.mean(qa / pa * adv.unsqueeze(2)) - 1.0 * kl.mean()
        loss.backward()
        opt.step()


def params(s):
    return torch.cat([p.detach().flatten() for p in s.generator.parameters()])


def test_single_term_reproduces_original():
    # one term {pop, exact, cross, beta 1 fixed} = update of the original code (full_cross), bit for bit
    import copy
    for share in (True, False):
        torch.manual_seed(0)
        s = RL_EDA(8, 6, DEVICE, 1, 16, 5, 0.001, 0.01, [2] * 8, "Tanh", share_params=share,
                   kl_terms=[dict(beta=1, data="pop", est="exact", ctx="cross")])
        s.reset_learned_parameters(3)
        sol, sc = s.sample_solutions(), torch.rand(3, 6)
        ref = copy.deepcopy(s)
        state = torch.get_rng_state()
        s.updateDistribution(sol, sc)
        torch.set_rng_state(state)
        reference_full_cross_update(ref, sol, sc)
        assert torch.equal(params(s), params(ref)), (params(s) - params(ref)).abs().max()
    print("single KL term {pop, exact, cross} = original update: OK")


def test_contexts_coincide_with_train_delta():
    # train_order=delta: sigma_T = sigma_G, so the contexts cross, gen and train give the same update
    out = {}
    for est, ctx in (("exact", "cross"), ("exact", "gen"), ("exact", "train"), ("k1", "cross"), ("k1", "gen")):
        torch.manual_seed(0)
        s = make_strategy(N=8, lambda_=6, train_order="delta", surrogate="ratio_train",
                          kl_terms=[dict(est=est, ctx=ctx), dict(data="fresh", M=12, est=est, ctx=ctx)])
        s.updateDistribution(s.sample_solutions(), torch.rand(3, 6))
        out[(est, ctx)] = params(s)
    for (est, ctx), p in out.items():
        assert torch.allclose(p, out[(est, "cross")], atol=1e-5), (est, ctx)
    print("train_order=delta: KL contexts cross = gen = train: OK")


def test_kl_term_checks():
    for bad in (dict(est="k1", ctx="train"), dict(ctx="same"), dict(data="pool"), dict(gamma=1.0), dict(M=0)):
        try:
            make_strategy(kl_terms=[bad])
        except AssertionError:
            continue
        raise AssertionError("KL term %s not rejected" % bad)
    s = make_strategy(kl_terms=[dict(), dict(beta=0, data="fresh")])
    assert [j for j, _ in s.kl_terms] == [1]          # beta = 0: term disabled
    from experiment import kl_terms_from_params, is_param
    assert is_param("kl3_ctx") and not is_param("kl3_foo") and not is_param("kl")
    terms = kl_terms_from_params(dict(kl1_beta=2.0, kl2_data="fresh", kl3_est="k1"))
    assert [t["beta"] for t in terms] == [2.0, 1.0, 1.0] and terms[1]["data"] == "fresh" and terms[2]["est"] == "k1"
    try:
        kl_terms_from_params(dict(kl1_beta=1.0, kl3_beta=1.0))
        raise RuntimeError("gap in the KL term numbers not rejected")
    except ValueError:
        pass
    print("KL term checks: OK")


def test_adaptive_beta():
    # PPO-KL rule per run and per term: tiny target -> beta doubled, huge target -> halved, clamped; fixed terms untouched
    for data, ctx in itertools.product(("pop", "fresh"), KL_CTX):
        s = make_strategy(N=8, lambda_=6, kl_terms=[
            dict(data=data, ctx=ctx, mode="adaptive", target=1e-9),
            dict(beta=0.3, data="fresh", M=6, est="k1"),
            dict(data=data, ctx=ctx, mode="adaptive", target=1e3, beta=2.0)])
        s.updateDistribution(s.sample_solutions(), torch.rand(3, 6).to(DEVICE))
        assert np.allclose(s.current_beta(1), 2.0) and np.allclose(s.current_beta(2), 0.3) \
            and np.allclose(s.current_beta(3), 1.0), (data, ctx, s.beta_runs)
    s = make_strategy(N=8, lambda_=6, kl_terms=[dict(mode="adaptive", target=1e-9, beta_max=1.5)])
    s.updateDistribution(s.sample_solutions(), torch.rand(3, 6).to(DEVICE))
    assert np.allclose(s.current_beta(1), 1.5)
    print("adaptive beta (per term): OK")


def smoke_all_combinations(budget=100, nb_train=2):
    import tempfile
    N, K, D, lambda_ = 32, 2, 2, 10
    tmp = tempfile.NamedTemporaryFile(suffix='.txt', delete=False).name
    nb_instances, nb_restarts = 1, 2
    vectorIndex_th = torch.tensor([D ** (K - i) for i in range(K + 1)], dtype=torch.float32)
    locus, contrib, _ = getTensorInstances_NK("instances/nk/%d/%d/" % (N, K), nb_instances, nb_restarts, lambda_, N, D, K, DEVICE)
    term_sets = [[dict(est="exact", ctx=c)] for c in KL_CTX] + [[dict(est="k1", ctx=c)] for c in ("cross", "gen")] \
        + [[dict(), dict(beta=0.5, data="fresh", M=15, est=e, ctx=c)] for e, c in (("exact", "cross"), ("exact", "gen"),
                                                                                   ("k1", "cross"), ("k1", "gen"))] \
        + [[dict(mode="adaptive"), dict(data="fresh", ctx="train", mode="adaptive", target=0.003)]]
    n = 0
    for g, t, a, su, terms, share in itertools.product(GEN_ORDERS, TRAIN_ORDERS, ADVANTAGES, SURROGATES, term_sets,
                                                        (True, False)):
        torch.manual_seed(0)
        s = RL_EDA(N, lambda_, DEVICE, 0, 16, nb_train, 0.001, 0.001, [D] * N, "relu",
                   gen_order=g, train_order=t, adv=a, surrogate=su, kl_terms=terms, share_params=share)
        scores = get_Score_trajectoriesNK_cuda(s, N, K, D, nb_instances, nb_restarts, budget, lambda_,
                                               vectorIndex_th, locus, contrib, DEVICE, False, tmp)
        assert all(math.isfinite(float(x)) for x in scores), (g, t, a, su, terms, scores)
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
    test_single_term_reproduces_original()
    test_contexts_coincide_with_train_delta()
    test_kl_term_checks()
    test_optimizers()
    test_adaptive_beta()
    smoke_all_combinations()
