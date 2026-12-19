import numpy as np
from metrics import *

def blob(cx, cy=50, size=100, s=10):
    y, x = np.mgrid[0:size, 0:size]
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s ** 2))

def test_cc_identical():
    a = blob(30); assert abs(cc(a, a) - 1) < 1e-6

def test_sim_identical():
    a = blob(30); assert abs(sim(a, a) - 1) < 1e-6

def test_bf_identical_mask():
    a = blob(50); m = binarize(a).astype(float)
    bf, bd = bf_and_bd(a, m); assert bf > 0.99 and bd < 0.5

def test_crl_instant_jump_is_zero():
    sals = [blob(20)] * 10 + [blob(80)] * 20
    assert cut_recovery_lag(sals, 10) == 0

def test_crl_never_moves_is_max():
    sals = [blob(20)] * 40
    assert cut_recovery_lag(sals, 10, max_lag=30) == 30

def test_crop_recovery_instant_vs_slow():
    target = [0.2] * 10 + [0.8] * 20
    instant = [0.2] * 10 + [0.8] * 20
    slow = [0.2] * 10 + list(np.linspace(0.2, 0.8, 20))
    assert crop_recovery_lag(instant, target, 10) == 0
    assert crop_recovery_lag(slow, target, 10) > 5

def test_jitter_zero_for_static():
    a, d = crop_jitter([0.5] * 20, []); assert a == 0 and d == 0
