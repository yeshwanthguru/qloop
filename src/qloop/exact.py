"""An exact classical solution of the waypoint-split problem, as a reference for any planner.

For the plain Ising instance (`qloop.qaoa.make_instance`) the energy E(z) = sum_{i<j} J_ij z_i z_j with J_ij > 0 is a weighted
maximum cut, which a mixed-integer program solves exactly (HiGHS through scipy) well beyond the sizes that enumeration reaches.
With y_ij = x_i xor x_j, minimising E is maximising sum J_ij y_ij subject to y_ij <= x_i + x_j and y_ij <= 2 - x_i - x_j; fixing
x_0 = 0 removes the global flip symmetry.

    from qloop.exact import solve
    res = solve(make_instance(30, seed=1), time_limit_s=60)
    print(res.energy, res.status, res.bitmask)
"""
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


@dataclass
class ExactResult:
    bitmask: int | None     # assignment, bit q = robot of waypoint q; None if the solver found nothing in time
    energy: float | None    # E(z) of that assignment
    status: int             # scipy milp status: 0 optimal, 1 iteration or time limit, others see scipy
    mip_gap: float
    seconds: float

    @property
    def optimal(self) -> bool:
        return self.status == 0


def solve_couplings(J, time_limit_s=60.0) -> ExactResult:
    """Solve min E(z) = z^T J z for an upper-triangular coupling matrix J with positive entries."""
    n = J.shape[0]
    iu = np.triu_indices(n, 1)
    npair = len(iu[0])
    nv = n + npair
    c = np.zeros(nv)
    c[n:] = -2.0 * J[iu]
    A = lil_matrix((2 * npair, nv))
    ub = np.zeros(2 * npair)
    for p, (i, j) in enumerate(zip(*iu)):
        A[2 * p, n + p], A[2 * p, i], A[2 * p, j] = 1, -1, -1                      # y <= x_i + x_j
        A[2 * p + 1, n + p], A[2 * p + 1, i], A[2 * p + 1, j] = 1, 1, 1             # y <= 2 - x_i - x_j
        ub[2 * p + 1] = 2.0
    hi = np.ones(nv)
    hi[0] = 0.0                                                                    # x_0 = 0
    t0 = time.time()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
               integrality=np.concatenate([np.ones(n), np.zeros(npair)]), bounds=Bounds(np.zeros(nv), hi),
               options={"time_limit": float(time_limit_s), "disp": False})
    dt = time.time() - t0
    if res.x is None:
        return ExactResult(None, None, int(res.status), float("nan"), dt)
    x = np.round(res.x[:n]).astype(int)
    z = 1 - 2 * x
    return ExactResult(int(sum(int(b) << q for q, b in enumerate(x))), float(z @ J @ z), int(res.status),
                       float(getattr(res, "mip_gap", float("nan"))), dt)


def solve(inst, time_limit_s=60.0) -> ExactResult:
    """Exact solution of a plain Ising instance from `make_instance`. (Makespan instances have linear terms and a true cost
    that is not Ising-form; for those use `qloop.classical.exact_enumeration`.)"""
    if getattr(inst, "h", None) is not None:
        raise ValueError("solve() handles plain Ising instances; use qloop.classical.exact_enumeration for makespan instances")
    return solve_couplings(inst.J, time_limit_s)
