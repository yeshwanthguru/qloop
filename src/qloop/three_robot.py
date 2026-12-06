"""Balanced waypoint assignment for THREE robots (a Potts-type problem), with QAOA and classical baselines.

This is a second problem class next to the two-robot split in `qloop.qaoa`. It is not wired into the PyBullet loop in
`qloop.loopsim`, which drives two robots; use it to study the planner itself.

Problem: m waypoints in the unit square, three robots starting at (0,0), (1,0), (0,1). Waypoint i is given to robot r_i in {0,1,2}.
The objective (minimised, and what QAOA optimises) is
    C(r) = sum_{i<j} d_ij [r_i == r_j]  +  lam * sum_k (n_k - m/3)^2,        lam = 0.5 * mean(d)
(within-group pairwise distance plus a balance penalty). Also available: the true makespan proxy T(r), the longest
nearest-neighbour tour of any robot, as a ratio T(chosen) / T(min).

Encoding: two qubits per waypoint, code = bit(2i) + 2 * bit(2i + 1) in {0,1,2,3}. The invalid code 3 is mapped to robot 2, so the
objective is defined on all 4^m basis states and nothing is discarded. As a consequence robot 2 has two codes (prior 1/2) against
1/4 for robots 0 and 1, uniform sampling is biased towards robot 2, and the landscape has degenerate minima; the approximation
ratio is normalised by the min and max of C over all 4^m states, so it stays in [0, 1] but "random is about 0.5" is only approximate.

The cost C is quartic in the Pauli-Z variables, so the circuit uses its exact least-squares quadratic Ising fit E (RZZ and RZ cost
layer, RX mixer). QAOA optimises the surrogate E and every method is scored on the true C. `inst.rho` is the Spearman correlation
between E and C, and `rank_frac` in `score_counts` is the share of all states with strictly lower cost than the chosen plan
(0 is optimal); it is reported because the approximation ratio saturates near 1 on this landscape. Sizes of 5 to 7 waypoints
(10 to 14 qubits) are practical.
"""
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from scipy.optimize import minimize
from scipy.stats import spearmanr

STARTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])


@dataclass
class ThreeRobotInstance:
    m: int               # waypoints
    n: int               # qubits (2 per waypoint)
    pts: np.ndarray
    C: np.ndarray        # (4^m,) true objective of every basis state
    T: np.ndarray        # (4^m,) true makespan proxy of every basis state
    E: np.ndarray        # (4^m,) quadratic Ising surrogate of C
    h: np.ndarray        # (n,) linear terms of the surrogate, normalised
    J: np.ndarray        # (n, n) upper-triangular couplings of the surrogate, normalised
    cmin: float
    cmax: float
    tmin: float
    rho: float           # Spearman correlation between E and C
    Cs: np.ndarray       # sorted C, for rank_frac


def _nn_len(start, pts):
    pos, rem, tot = start, list(range(len(pts))), 0.0
    while rem:
        d = np.linalg.norm(pts[rem] - pos, axis=1)
        j = int(np.argmin(d))
        tot += d[j]
        pos = pts[rem[j]]
        rem.pop(j)
    return tot


def decode(x, m):
    """Robot (0, 1 or 2) of each of the m waypoints for basis state x (invalid code 3 means robot 2)."""
    return np.minimum([(x >> (2 * i)) & 3 for i in range(m)], 2).astype(int)


def make_instance(m, seed) -> ThreeRobotInstance:
    rng = np.random.default_rng(seed)
    pts = rng.random((m, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    lam = 0.5 * d[np.triu_indices(m, 1)].mean()
    n = 2 * m
    x = np.arange(2 ** n)
    code = (x[:, None] >> (2 * np.arange(m))) & 3
    r = np.minimum(code, 2)
    C = np.zeros(2 ** n)
    for i in range(m):
        for j in range(i + 1, m):
            C += d[i, j] * (r[:, i] == r[:, j])
    for k in range(3):
        C += lam * ((r == k).sum(1) - m / 3) ** 2
    pw = 3 ** np.arange(m)                                    # true makespan proxy per 3^m assignment, then lookup
    T3 = np.empty(3 ** m)
    for a in range(3 ** m):
        ra = (a // pw) % 3
        T3[a] = max(_nn_len(STARTS[k], pts[ra == k]) for k in range(3))
    T = T3[r @ pw]
    z = 1 - 2 * ((x[:, None] >> np.arange(n)) & 1)            # quadratic Ising least-squares surrogate over the 2m qubits
    iu = np.triu_indices(n, 1)
    X = np.column_stack([np.ones(2 ** n), z, z[:, iu[0]] * z[:, iu[1]]])
    coef = np.linalg.lstsq(X, C, rcond=None)[0]
    h = coef[1:1 + n]
    J = np.zeros((n, n))
    J[iu] = coef[1 + n:]
    s = max(np.abs(h).max(), np.abs(J).max())
    h, J = h / s, J / s
    E = np.einsum("si,ij,sj->s", z, J, z) + z @ h
    return ThreeRobotInstance(m, n, pts, C, T, E, h, J, float(C.min()), float(C.max()), float(T.min()),
                              float(spearmanr(E, C)[0]), np.sort(C))


def ar(inst, e):
    """Approximation ratio of an objective value e: 1 is the best state, 0 the worst."""
    return float((inst.cmax - e) / (inst.cmax - inst.cmin))


def _state(inst, g, b):
    n = inst.n
    psi = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    for gi, bi in zip(g, b):
        psi *= np.exp(-1j * gi * inst.E)
        c, s = np.cos(bi), -1j * np.sin(bi)
        for q in range(n):
            v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
            psi = np.stack([c * v[:, 0] + s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1).reshape(-1)
    return psi


def tune(inst, p, restarts=6, seed=0):
    """QAOA angles tuned on an exact noise-free simulation of the surrogate; returns (gammas, betas)."""
    rng = np.random.default_rng(seed)

    def f(x):
        return float(np.real(np.sum(np.abs(_state(inst, x[:p], x[p:])) ** 2 * inst.E)))

    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, 1.5, p)])
        r = minimize(f, x0, method="COBYLA", options={"maxiter": 200, "rhobeg": 0.4})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:p], best.x[p:]


def qaoa_circuit(inst, gammas, betas) -> QuantumCircuit:
    n = inst.n
    qc = QuantumCircuit(n, n)
    qc.h(range(n))
    for g, b in zip(gammas, betas):
        for i in range(n):
            for j in range(i + 1, n):
                qc.rzz(2 * g * inst.J[i, j], i, j)
        for q in range(n):
            qc.rz(2 * g * inst.h[q], q)
        for q in range(n):
            qc.rx(2 * b, q)
    qc.measure(range(n), range(n))
    return qc


def score_counts(inst, counts) -> dict:
    """Quality of the sampled plans on the true objective: ar_best, ar_mean, p_opt (share of shots at the optimum), the
    makespan ratio and rank_frac of the best sampled plan, and the best state itself."""
    en = {int(s.replace(" ", ""), 2): v for s, v in counts.items()}
    tot = sum(en.values())
    xb = min(en, key=lambda x: inst.C[x])
    return dict(ar_best=ar(inst, inst.C[xb]), ar_mean=ar(inst, sum(inst.C[x] * v for x, v in en.items()) / tot),
                p_opt=sum(v for x, v in en.items() if inst.C[x] <= inst.cmin + 1e-9) / tot,
                makespan_ratio=float(inst.T[xb] / inst.tmin) if inst.tmin > 0 else float("nan"),
                rank_frac=float(np.searchsorted(inst.Cs, inst.C[xb] - 1e-9) / len(inst.C)), best=xb)


def random_sampling(inst, shots, seed):
    """Approximation ratio of the best of `shots` uniform samples."""
    xs = np.random.default_rng(seed).integers(0, 2 ** inst.n, shots)
    return ar(inst, inst.C[xs].min())


def local_search(inst, restarts=20, seed=0):
    """1-flip descent on the 2m bits from random starts; returns the best state found."""
    rng, best = np.random.default_rng(seed), None
    for _ in range(restarts):
        x = int(rng.integers(0, 2 ** inst.n))
        improved = True
        while improved:
            improved = False
            for q in range(inst.n):
                y = x ^ (1 << q)
                if inst.C[y] < inst.C[x]:
                    x, improved = y, True
        if best is None or inst.C[x] < inst.C[best]:
            best = x
    return best
