"""Wersja wsadowa modelu (run_net_batch, net_cycles_arr) daje to samo co wersja
obraz po obrazie (run_net, net_image_cycles), łącznie z przypadkami nasycenia."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.ref_model import NetQ, LayerCfg, run_net, run_net_batch  # noqa: E402
from snn.cycles import net_image_cycles, net_cycles_arr, word_counts  # noqa: E402


def _check(net, B=40, T=12, rate=0.2, seed=0):
    rng = np.random.default_rng(seed)
    sp = rng.random((B, T, net.cfg1.n_in)) < rate
    counts_b, hid_b = run_net_batch(net, sp)
    cyc_b = {}
    for P1, ev in [(1, False), (4, True), (8, True)]:
        cyc_b[(P1, ev)] = net_cycles_arr(word_counts(sp, 32), word_counts(hid_b, 32),
                                         net.cfg1.n_in, net.cfg1.n_out, net.cfg2.n_out,
                                         P1, net.cfg2.n_out, 32, ev)
    for b in range(B):
        c, log = run_net(net, sp[b])
        assert np.array_equal(c, counts_b[b])
        assert np.array_equal(np.array(log["spk_hid"]), hid_b[b])
        for (P1, ev), arr in cyc_b.items():
            assert arr[b] == net_image_cycles(sp[b], log, net.cfg1.n_out, net.cfg2.n_out,
                                              P1, net.cfg2.n_out, 32, ev)


def test_random_with_saturation():
    rng = np.random.default_rng(1)
    for v_bits, lm in [(16, "shift"), (10, "shift"), (10, "mul")]:
        W1 = rng.integers(-60, 128, size=(100, 16))      # przewaga dodatnich -> nasycenie
        W2 = rng.integers(-128, 128, size=(16, 5))
        kw = dict(leak_mode=lm, leak_k=3, beta_q=200, v_bits=v_bits)
        net = NetQ(W1, W2, LayerCfg(100, 16, 300, **kw), LayerCfg(16, 5, 150, **kw))
        _check(net, seed=v_bits)


def test_trained_weights():
    p = os.path.join(ROOT, "weights", "snn_q.npz")
    _check(NetQ.load(p), B=20, T=25, rate=0.13)


if __name__ == "__main__":
    test_random_with_saturation()
    test_trained_weights()
    print("OK")
