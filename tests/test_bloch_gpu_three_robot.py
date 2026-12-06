import numpy as np
import pytest
from qiskit import QuantumCircuit

from qloop import AerIdealBackend
from qloop.bloch import bloch_from_counts, exact_bloch, tomography_circuits
from qloop.qaoa import make_instance, tune as tune_cpu
from qloop.three_robot import (decode, local_search, make_instance as make3, qaoa_circuit, random_sampling, score_counts,
                               tune as tune3)


# ---- Bloch tomography ----------------------------------------------------------------------------------------------------------
def _circ():
    qc = QuantumCircuit(3, 3)
    qc.h(0); qc.rx(0.7, 1); qc.cx(1, 2); qc.rz(0.4, 0)
    qc.measure(range(3), range(3))
    return qc


def test_exact_bloch_of_known_states():
    qc = QuantumCircuit(2, 2)
    qc.h(0)                                          # qubit 0 on +x, qubit 1 on +z
    v = exact_bloch(qc)
    assert np.allclose(v[0], [1, 0, 0]) and np.allclose(v[1], [0, 0, 1])


def test_tomography_matches_exact():
    qc = _circ()
    be = AerIdealBackend()
    counts = [be.run(c, 20000, seed=3).counts for c in tomography_circuits(qc)]
    assert np.abs(bloch_from_counts(counts, 3) - exact_bloch(qc)).max() < 0.03


# ---- GPU tuning (skipped without CuPy and a GPU) ---------------------------------------------------------------------------
def test_gpu_tuning_agrees_with_cpu():
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from qloop.gpu import tune as tune_gpu
    inst = make_instance(8, seed=5)
    gc, bc, fc = tune_cpu(inst, 2, seed=1)
    gg, bg, fg = tune_gpu(inst, 2, seed=1)
    assert fg == pytest.approx(fc, abs=1e-6)
    assert np.allclose(gg, gc, atol=1e-4) and np.allclose(bg, bc, atol=1e-4)


def test_gpu_module_imports_without_cupy():
    import qloop.gpu                                  # importing must never need CuPy
    assert hasattr(qloop.gpu, "tune")


# ---- three robots --------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def inst3():
    return make3(4, seed=7)


def test_three_robot_instance_shapes_and_decoding(inst3):
    assert inst3.n == 8 and inst3.C.shape == (2 ** 8,) and inst3.T.shape == inst3.C.shape
    assert inst3.cmin == inst3.C.min() and inst3.cmin < inst3.cmax and inst3.tmin > 0
    assert -1 <= inst3.rho <= 1
    assert list(decode(0b00_01_10_11, 4)) == [2, 2, 1, 0]          # codes 3 -> robot 2, per waypoint from the low bits
    assert set(decode(0b11111111, 4)) == {2}


def test_balance_penalty_prefers_even_splits(inst3):
    best = decode(int(np.argmin(inst3.C)), 4)
    sizes = sorted(np.bincount(best, minlength=3))
    assert sizes == [0, 2, 2] or sizes == [1, 1, 2]                 # never all four waypoints on one robot
    assert max(np.bincount(best, minlength=3)) < 4


def test_qaoa_beats_random_sampling_on_an_ideal_backend(inst3):
    g, b = tune3(inst3, 2, seed=0)
    counts = AerIdealBackend().run(qaoa_circuit(inst3, g, b), 512, seed=0).counts
    s = score_counts(inst3, counts)
    assert 0 <= s["rank_frac"] <= 1 and 0 <= s["ar_best"] <= 1 and s["p_opt"] >= 0
    assert s["ar_mean"] > 0.5                                         # sampled plans beat the average state
    assert s["rank_frac"] < 0.1


def test_classical_baselines(inst3):
    x = local_search(inst3, restarts=30, seed=0)
    assert inst3.C[x] <= inst3.C.min() + 0.25 * (inst3.cmax - inst3.cmin)
    assert 0 <= random_sampling(inst3, 64, seed=0) <= 1
