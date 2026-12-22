## Block-structured binary benchmarks on which product models (UMDA-like) are known to fail:
##   TRAP : concatenated deceptive trap-k functions (k = type_instance, 5 by default). Each block of k bits contributes
##          k if its unitation u (number of ones) is k, else k - 1 - u: the all-ones block is the optimum, the all-zeros
##          block a deceptive attractor (k - 1), and the marginal statistics point toward zeros. Optimum: N (all ones).
##   HIFF : hierarchical if-and-only-if (Watson et al. 1998). Each block of size 2^l (l = 0 .. log2 N) contributes 2^l if
##          all its bits are equal (all 0 or all 1). Two optima (all 0, all 1), value N (log2 N + 1).
## In both problems the positions of the variables are shuffled by a random permutation fixed per instance (instance i
## uses np.random.RandomState(1000 + i)), so that the blocks are not contiguous: the model has to discover them. The
## permutation does not depend on the seed of the run. Both are maximized.
import math

import numpy as np
import torch
from tqdm import tqdm


def block_permutations(N, nb_instances, nb_restarts, device):
    """(nb_instances * nb_restarts) x N permutations, instance by instance (run r = instance * nb_restarts + restart)."""
    perms = [np.random.RandomState(1000 + i).permutation(N) for i in range(1, nb_instances + 1)]
    P = torch.tensor(np.stack(perms), dtype=torch.long, device=device)
    return P.repeat_interleave(nb_restarts, dim=0)


def trap_score(x, perm, k):
    """x: runs x lambda x N in {0, 1}; perm: runs x N. Concatenated trap-k on the permuted positions."""
    R, L, N = x.shape
    xp = torch.gather(x, 2, perm.unsqueeze(1).expand(R, L, N))
    u = xp.reshape(R, L, N // k, k).sum(3)
    return torch.where(u == k, torch.full_like(u, k), k - 1 - u).sum(2)


def hiff_score(x, perm):
    """x: runs x lambda x N in {0, 1}, N a power of 2; perm: runs x N. HIFF on the permuted positions."""
    R, L, N = x.shape
    xp = torch.gather(x, 2, perm.unsqueeze(1).expand(R, L, N))
    total = torch.full((R, L), float(N), device=x.device)                 # level 0: every bit counts 1
    size = 2
    while size <= N:
        b = xp.reshape(R, L, N // size, size)
        s = b.sum(3)
        uniform = (s == 0) | (s == size)
        total = total + size * uniform.float().sum(2)
        size *= 2
    return total


def optimum(type_problem, N, k=5):
    return float(N) if type_problem == "TRAP" else float(N * (int(math.log2(N)) + 1))


def check_dims(type_problem, N, k):
    if type_problem == "TRAP" and (k < 2 or N % k != 0):
        raise ValueError("TRAP: dim must be a multiple of k = type_instance (k >= 2), not N=%d, k=%d" % (N, k))
    if type_problem == "HIFF" and (N < 2 or N & (N - 1)):
        raise ValueError("HIFF: dim must be a power of 2, not %d" % N)


def get_Score_trajectoriesBlocks_cuda(strategy, type_problem, N, k, nb_instances, nb_restarts, budget, device, verbose,
                                      logger=None, log_every=100):
    """Same loop as get_Score_trajectoriesNK_cuda (best-so-far per run, Hamming distances, diagnostics, logger)."""
    check_dims(type_problem, N, k)
    strategy.reset_learned_parameters(nb_instances * nb_restarts)
    perm = block_permutations(N, nb_instances, nb_restarts, device)
    bestScore = torch.ones(nb_instances * nb_restarts, device=device) * (-99999)
    size_pop = strategy.lambda_
    nb_iterations = budget // size_pop
    pbar = tqdm(range(nb_iterations)) if verbose else range(nb_iterations)

    for epoch in pbar:
        tensor_solution = strategy.sample_solutions()                      # runs x lambda x N x 1
        x = tensor_solution.squeeze(3)
        if type_problem == "TRAP":
            tensor_score = trap_score(x, perm, k).float()
        else:
            tensor_score = hiff_score(x, perm)

        current_score = torch.max(tensor_score, dim=1).values
        index_solution = torch.argmax(tensor_score, dim=1)
        index_solution = index_solution.unsqueeze(1).unsqueeze(2).unsqueeze(3).repeat(1, 1, N, 1)
        best_current_solution = torch.gather(tensor_solution, 1, index_solution).squeeze(3).squeeze(1)
        if epoch == 0:
            bestGlobalSolution = best_current_solution
        else:
            better = (current_score > bestScore).unsqueeze(1).repeat(1, N)
            bestGlobalSolution = torch.where(better, best_current_solution, bestGlobalSolution)
        bestScore = torch.where(current_score > bestScore, current_score, bestScore)

        log_now = logger is not None and (((epoch + 1) * size_pop) % log_every == 0 or epoch == nb_iterations - 1)
        diag = None
        if log_now:
            dist = (x != bestGlobalSolution.unsqueeze(1)).sum(2).float().cpu().numpy()
            if getattr(strategy, "diagnostics", False):
                diag = strategy.order_diagnostics(best=bestGlobalSolution)
                strategy.log_update = True

        strategy.updateDistribution(tensor_solution, tensor_score)
        if getattr(strategy, "last_update_diag", None) is not None:
            if diag is not None:
                diag.update(strategy.last_update_diag)
            strategy.last_update_diag = None

        if verbose:
            pbar.set_postfix(bestScore=torch.mean(bestScore).item())
        if log_now:
            logger((epoch + 1) * size_pop, bestScore.cpu().numpy(), dist, diag)

    return bestScore.cpu().numpy()
