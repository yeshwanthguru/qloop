"""Optional GPU (CuPy) version of the QAOA angle tuning in `qloop.qaoa.tune`, for 16 to 20 qubits.

Same algorithm as the NumPy version (exact state-vector evolution, COBYLA with 6 restarts of 200 evaluations, identical random
start points for a given seed); only the state-vector arithmetic runs on the GPU, so the angles agree with the CPU version up to
floating-point rounding. Needs CuPy built for your CUDA version (`pip install cupy-cuda12x`, see the CuPy docs) and a GPU; importing
this module without CuPy is fine, calling `tune` without it raises an ImportError that says so.

    from qloop.gpu import tune
    gammas, betas, energy = tune(inst, p=2)          # same return values as qloop.qaoa.tune
"""
import numpy as np
from scipy.optimize import minimize


def _cupy():
    try:
        import cupy as cp
    except ImportError as e:                       # pragma: no cover - depends on the machine
        raise ImportError("qloop.gpu needs CuPy and a CUDA GPU: install the build that matches your CUDA version "
                          "(for example `pip install cupy-cuda12x`)") from e
    return cp


def _energy(cp, C_gpu, n, params, p):
    gammas, betas = params[:p], params[p:]
    psi = cp.full(2 ** n, 2 ** (-n / 2), dtype=cp.complex128)
    for g, b in zip(gammas, betas):
        psi *= cp.exp(-1j * float(g) * C_gpu)
        c, s = np.cos(b), -1j * np.sin(b)
        for q in range(n):
            v = psi.reshape(2 ** (n - q - 1), 2, 2 ** q)
            psi = cp.stack([c * v[:, 0] + s * v[:, 1], s * v[:, 0] + c * v[:, 1]], axis=1).reshape(-1)
    return float(cp.sum(cp.abs(psi) ** 2 * C_gpu).real)


def tune(inst, p, restarts=6, seed=0):
    """GPU counterpart of `qloop.qaoa.tune`: returns (gammas, betas, tuned energy)."""
    cp = _cupy()
    C_gpu = cp.asarray(inst.C)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, 1.5, p), rng.uniform(0, 1.5, p)])
        r = minimize(lambda x: _energy(cp, C_gpu, inst.n, x, p), x0, method="COBYLA",
                     options={"maxiter": 200, "rhobeg": 0.4})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[:p], best.x[p:], float(best.fun)
