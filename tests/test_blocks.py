## TRAP (concatenated deceptive trap-k) and HIFF on permuted positions: values of known solutions, deception of the
## trap, instance permutations, and a short end-to-end run of RL-EDA and UMDA through run_experiment.
## Run from the repository root:  python -m tests.test_blocks
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.blocks import block_permutations, hiff_score, optimum, trap_score


def _brute_hiff(bits):
    # recursive definition of Watson et al.: f(B) = |B| if B uniform else 0, plus f(left) + f(right)
    n = len(bits)
    v = n if (all(b == 0 for b in bits) or all(b == 1 for b in bits)) else 0
    if n == 1:
        return v
    return v + _brute_hiff(bits[:n // 2]) + _brute_hiff(bits[n // 2:])


def test_trap():
    k, N = 5, 20
    perm = block_permutations(N, 3, 2, "cpu")
    assert perm.shape == (6, N) and torch.equal(perm[0], perm[1]) and not torch.equal(perm[0], perm[2])
    assert all(sorted(p.tolist()) == list(range(N)) for p in perm)
    ones, zeros = torch.ones(6, 1, N), torch.zeros(6, 1, N)
    assert torch.all(trap_score(ones, perm, k) == N) and optimum("TRAP", N) == N
    assert torch.all(trap_score(zeros, perm, k) == N // k * (k - 1))       # deceptive attractor: k - 1 per block
    # one block with u ones (on its permuted positions), the others all zeros: k - 1 - u (or k if u = k)
    for u in range(k + 1):
        x = torch.zeros(6, 1, N)
        for r in range(6):
            x[r, 0, perm[r, :u]] = 1
        expected = (k if u == k else k - 1 - u) + (N // k - 1) * (k - 1)
        assert torch.all(trap_score(x, perm, k) == expected), u
    # identity permutation, random x: per block formula
    idp = torch.arange(N).repeat(6, 1)
    x = torch.randint(0, 2, (6, 4, N)).float()
    u = x.reshape(6, 4, N // k, k).sum(3)
    ref = torch.where(u == k, torch.full_like(u, k), k - 1 - u).sum(2)
    assert torch.equal(trap_score(x, idp, k), ref)
    print("TRAP: optimum N, deceptive all-zeros = N(k-1)/k, block values, permutations: OK")


def test_hiff():
    N = 16
    perm = block_permutations(N, 2, 1, "cpu")
    opt = N * (int(math.log2(N)) + 1)
    assert optimum("HIFF", N) == opt
    assert torch.all(hiff_score(torch.ones(2, 1, N), perm) == opt)
    assert torch.all(hiff_score(torch.zeros(2, 1, N), perm) == opt)
    torch.manual_seed(0)
    x = torch.randint(0, 2, (2, 8, N)).float()
    s = hiff_score(x, perm)
    for r in range(2):
        for i in range(8):
            xp = x[r, i, perm[r]].long().tolist()
            assert s[r, i].item() == _brute_hiff(xp), (r, i)
    print("HIFF: two optima N(log2 N + 1), equal to the recursive definition on random solutions: OK")


def test_run_experiment():
    from experiment import run_experiment
    for prob, dim, ti in (("TRAP", 20, 5), ("HIFF", 16, 0)):
        for strat in ("RL-EDA", "UMDA"):
            rows = []
            scores, _ = run_experiment(prob, dim, ti, logger=lambda e, s, d, g: rows.append((e, s.mean())),
                                       log_every=20, type_strategy=strat, device="cpu", nb_instances_test=2,
                                       nb_restarts=2, budget=60, nb_train=2, diagnostics=(strat == "RL-EDA"))
            assert scores.shape == (4,) and np.all(scores <= optimum(prob, dim)) and np.all(scores > 0), scores
            assert [e for e, _ in rows] == [20, 40, 60], rows
    print("run_experiment TRAP / HIFF with RL-EDA and UMDA: OK")


if __name__ == "__main__":
    test_trap()
    test_hiff()
    test_run_experiment()
