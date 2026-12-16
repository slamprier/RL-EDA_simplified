## Relative log odds ratio part of est=pair (or_norm=rel) and schedules of the fixed coefficients (sched=lin/geom).
import numpy as np
import pytest
import torch
from eda_strategies.RL_EDA import RL_EDA, make_kl_term

DEVICE = "cpu"


def make_strategy(N=8, lambda_=6, **kw):
    s = RL_EDA(N, lambda_, DEVICE, 0, 16, 2, 0.001, 0.001, [2] * N, "relu", **kw)
    s.reset_learned_parameters(3)
    return s


def _cond_tables(J):
    return torch.log(J / J.sum(0, keepdim=True)), torch.log(J / J.sum(1, keepdim=True))


def test_rel_or_is_scale_invariant_and_bounded():
    g = torch.Generator().manual_seed(3)
    for ca, cb in [(2, 2), (3, 4)]:
        la = torch.randn(ca, cb, generator=g, dtype=torch.float64)
        lb = torch.randn(ca, cb, generator=g, dtype=torch.float64)
        o_abs, r = RL_EDA.log_or_gap(la, lb)
        o_rel, r2 = RL_EDA.log_or_gap(la, lb, eps=0.0)
        assert torch.allclose(r, r2)
        for s in (0.01, 0.1, 10.0):
            o_s, _ = RL_EDA.log_or_gap(s * la, s * lb, eps=0.0)
            assert torch.allclose(o_s, o_rel)                              # no gain in shrinking both sides
            assert torch.allclose(RL_EDA.log_or_gap(s * la, s * lb)[0], s ** 2 * o_abs)   # abs part shrinks as s^2
        assert 0 <= o_rel <= 2 + 1e-12                                     # (a - b)^2 <= 2 (a^2 + b^2)


def test_rel_or_binary_formula_and_consistency():
    J1 = torch.tensor([[0.4, 0.1], [0.2, 0.3]], dtype=torch.float64)
    J2 = torch.tensor([[0.1, 0.3], [0.3, 0.3]], dtype=torch.float64)
    lor = lambda J: torch.log(J[0, 0] * J[1, 1] / (J[0, 1] * J[1, 0]))
    la, _ = _cond_tables(J1)
    _, lb = _cond_tables(J2)
    o, _ = RL_EDA.log_or_gap(la, lb, eps=0.01)
    a, b = lor(J1), lor(J2)
    assert torch.allclose(o, (a - b) ** 2 / (a ** 2 + b ** 2 + 0.01))
    la1, lb1 = _cond_tables(J1)
    assert RL_EDA.log_or_gap(la1, lb1, eps=0.01)[0] < 1e-20                # consistent: 0


def test_schedules():
    s = make_strategy(lambda_=10, kl_terms=[dict(), dict(beta=10.0, data="pop", est="pair", kappa=1.0, sched="lin",
                                                         beta0=0.0, ramp=1000)])
    t = dict(s.kl_terms)[2]
    s.nb_updates = 0
    assert np.isclose(s.scheduled_beta(t), 10.0 * 10 / 1000)              # first update: 1 generation evaluated
    s.nb_updates = 49
    assert np.isclose(s.scheduled_beta(t), 5.0)
    s.nb_updates = 500
    assert np.isclose(s.scheduled_beta(t), 10.0)
    assert np.allclose(s.current_beta(2), 10.0) and np.allclose(s.current_beta(1), 1.0)
    tg = make_kl_term(dict(beta=10.0, est="pair", data="pop", sched="geom", beta0=0.1, ramp=1000))
    s.nb_updates = 49
    assert np.isclose(s.scheduled_beta(tg), 1.0)                           # geometric mean of 0.1 and 10
    s.nb_updates = 99
    assert np.isclose(s.scheduled_beta(tg), 10.0)
    assert s.scheduled_beta(make_kl_term(dict(beta=3.0))) == 3.0          # const


def test_bad_terms():
    for bad in (dict(or_norm="x"), dict(sched="x"), dict(or_norm="rel"),            # rel: est=pair only
                dict(sched="lin", mode="adaptive"), dict(sched="geom", beta0=0.0, est="pair", data="pop"),
                dict(sched="lin", ramp=0)):
        with pytest.raises(AssertionError):
            make_kl_term(bad)


def test_updates_run_and_count():
    s = make_strategy(N=8, lambda_=6, kl_terms=[
        dict(ctx="train"),
        dict(beta=0.1, data="pop", est="pair", kappa=100.0, or_norm="rel", sched="geom", beta0=0.001, ramp=60)])
    s.diagnostics = True
    betas = []
    for _ in range(3):
        s.updateDistribution(s.sample_solutions(), torch.rand(3, 6))
        betas.append(float(s.current_beta(2)[0]))
    assert s.nb_updates == 3
    assert betas[0] < betas[1] < betas[2] <= 0.1 + 1e-12, betas
    s.reset_learned_parameters(3)
    assert s.nb_updates == 0
