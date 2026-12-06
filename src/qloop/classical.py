"""Classical baselines for the same Ising problem, given the same sample budget."""
import numpy as np


def random_sampling(inst, shots, seed):
    rng = np.random.default_rng(seed)
    xs = rng.integers(0, 2 ** inst.n, shots)
    return _ar(inst, inst.C[xs].min())


def local_search(inst, restarts=20, seed=0):
    """Greedy 1-flip descent from random starts (a strong, cheap classical heuristic)."""
    rng = np.random.default_rng(seed)
    n, best = inst.n, np.inf
    for _ in range(restarts):
        x = int(rng.integers(0, 2 ** n))
        improved = True
        while improved:
            improved = False
            for q in range(n):
                y = x ^ (1 << q)
                if inst.C[y] < inst.C[x]:
                    x, improved = y, True
        best = min(best, inst.C[x])
    return _ar(inst, best)


def _ar(inst, e):
    return float((inst.e_max - e) / (inst.e_max - inst.e_min))


def local_search_best(inst, restarts=20, seed=0, cost=None):
    """Like local_search but returns the best bitstring index (the actual assignment)."""
    cost = inst.C if cost is None else cost
    rng = np.random.default_rng(seed)
    n, best_x = inst.n, None
    for _ in range(restarts):
        x = int(rng.integers(0, 2 ** n))
        improved = True
        while improved:
            improved = False
            for q in range(n):
                y = x ^ (1 << q)
                if cost[y] < cost[x]:
                    x, improved = y, True
        if best_x is None or cost[x] < cost[best_x]:
            best_x = x
    return best_x


def anneal(cost, n, budget, rng):
    """Single-bit-flip Metropolis simulated annealing with geometric cooling and exactly `budget` cost evaluations.
    The starting temperature is the mean |delta| over the n one-flip neighbours of the random start (those evaluations
    count towards the budget). Returns the list of visited states (with repeats)."""
    if budget <= n + 1:
        raise ValueError("budget must exceed n + 1 evaluations")
    x = int(rng.integers(0, 2 ** n))
    fx = cost[x]
    visited = [x]
    deltas = []
    for q in range(n):
        y = x ^ (1 << q)
        visited.append(y)
        deltas.append(abs(cost[y] - fx))
    temp = max(float(np.mean(deltas)), 1e-12)
    steps = budget - len(visited)
    alpha = 0.02 ** (1.0 / max(steps - 1, 1))          # temperature falls to 2% of its start
    for _ in range(steps):
        y = x ^ (1 << int(rng.integers(0, n)))
        fy = cost[y]
        visited.append(y)
        if fy <= fx or rng.random() < np.exp(-(fy - fx) / temp):
            x, fx = y, fy
        temp *= alpha
    return visited


def _best_true(inst, xs):
    xs = np.asarray(xs)
    return int(xs[np.argmin(inst.T[xs])])


def sa_true(inst, budget=128, seed=0):
    """Simulated annealing on the true cost (needs a makespan instance); returns the best assignment found."""
    return _best_true(inst, anneal(inst.T, inst.n, budget, np.random.default_rng(seed)))


def sa_surrogate_rerank(inst, budget=128, seed=0):
    """Simulated annealing on the Ising surrogate, then the visited states are re-ranked by true cost."""
    return _best_true(inst, np.unique(anneal(inst.C, inst.n, budget, np.random.default_rng(seed))))


def exact_enumeration(inst):
    """The certified optimum of a makespan instance: argmin of the true cost over all 2^n assignments."""
    return int(np.argmin(inst.T))


def true_ratio(inst, x):
    """True cost of assignment x divided by the optimum (1.0 is optimal)."""
    return float(inst.T[x] / inst.T.min())
