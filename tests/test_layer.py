"""Test warstwy LIF: symulacja MyHDL porównana bit w bit z modelem referencyjnym
(impulsy wyjściowe w każdym kroku) oraz zgodność liczby taktów z modelem analitycznym.

    python -m pytest tests/test_layer.py -q        albo        python tests/test_layer.py
"""
import os
import sys
from math import ceil

import numpy as np
from myhdl import block, Signal, intbv, ResetSignal, always, instance, delay, StopSimulation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from snn.lif_layer import lif_layer, layer_cycles, clear_cycles  # noqa: E402
from snn.ref_model import LayerCfg, layer_step  # noqa: E402


def pack_words(bits, IW):
    NW = ceil(len(bits) / IW)
    words = []
    for w in range(NW):
        v = 0
        for k, b in enumerate(bits[w * IW:(w + 1) * IW]):
            v |= int(b) << k
        words.append(v)
    return words


def run_layer_sim(W, spikes, cfg: LayerCfg, P, IW, event, n_images=1, load_via_port=False):
    """spikes: bool [n_images, T, n_in]. Zwraca (spk_hw [n_images,T,n_out], cycles_steps, cycles_clear)."""
    n_in, n_out = W.shape
    G = n_out // P
    NW = ceil(n_in / IW)
    res = {"spk": [], "cyc": [], "clr": []}

    @block
    def tb():
        clk = Signal(bool(0))
        rst = ResetSignal(0, active=1, isasync=False)
        start, clear, busy, done = [Signal(bool(0)) for _ in range(4)]
        in_raddr = Signal(intbv(0, min=0, max=max(NW, 2)))
        in_rdata = Signal(intbv(0)[IW:])
        out_spk = Signal(intbv(0)[n_out:])
        w_we = Signal(bool(0))
        w_lane = Signal(intbv(0, min=0, max=max(P, 2)))
        w_addr = Signal(intbv(0, min=0, max=max(n_in * G, 2)))
        w_data = Signal(intbv(0, min=-128, max=128))
        inmem = [0] * NW

        dut = lif_layer(clk, rst, start, clear, busy, done, in_raddr, in_rdata, out_spk,
                        w_we, w_lane, w_addr, w_data,
                        N_IN=n_in, N_OUT=n_out, P=P, IW=IW, TH=cfg.th, LEAK_MODE=cfg.leak_mode,
                        LEAK_K=cfg.leak_k, BETA_Q=cfg.beta_q, QBITS=cfg.qbits,
                        W_BITS=cfg.w_bits, V_BITS=cfg.v_bits, EVENT=event,
                        w_init=None if load_via_port else W)

        @always(delay(5))
        def clkgen():
            clk.next = not clk

        @always(clk.posedge)
        def inram():
            in_rdata.next = inmem[int(in_raddr)]

        @instance
        def drive():
            rst.next = 1
            for _ in range(2):
                yield clk.posedge
            rst.next = 0
            if load_via_port:
                for i in range(n_in):
                    for j in range(n_out):
                        w_we.next = 1
                        w_lane.next = j % P
                        w_addr.next = i * G + j // P
                        w_data.next = int(W[i, j])
                        yield clk.posedge
                w_we.next = 0
            for im in range(n_images):
                clear.next = 1
                yield clk.posedge
                clear.next = 0
                n = 1
                while not done:
                    yield clk.posedge
                    n += 1
                res["clr"].append(n)
                out = []
                for t in range(spikes.shape[1]):
                    inmem[:] = pack_words(spikes[im, t], IW)
                    start.next = 1
                    yield clk.posedge
                    start.next = 0
                    n = 1
                    while not done:
                        yield clk.posedge
                        n += 1
                    res["cyc"].append(n)
                    v = int(out_spk.val)
                    out.append([(v >> j) & 1 for j in range(n_out)])
                res["spk"].append(out)
            raise StopSimulation

        return clkgen, inram, drive, dut

    tb().run_sim(quiet=True)
    return np.array(res["spk"], dtype=bool), res["cyc"], res["clr"]


def ref_run(W, spikes, cfg):
    out = []
    for im in range(spikes.shape[0]):
        v = np.zeros(W.shape[1], np.int64)
        o = []
        for t in range(spikes.shape[1]):
            s, v = layer_step(v, spikes[im, t], W, cfg)
            o.append(s)
        out.append(o)
    return np.array(out, dtype=bool)


CONFIGS = [
    # n_in, n_out, P, IW, event, leak_mode
    (40, 12, 1, 8, False, "shift"),
    (40, 12, 1, 8, True, "shift"),
    (40, 12, 4, 8, True, "shift"),
    (40, 12, 12, 8, True, "shift"),     # G = 1: przekazanie (forwarding) w każdym takcie
    (37, 6, 3, 16, False, "mul"),       # niepełne ostatnie słowo, upływ z mnożeniem
    (37, 6, 6, 16, True, "mul"),
    (70, 10, 5, 32, True, "shift"),
]


def make_case(n_in, n_out, seed, T=12, n_images=2, sat=False):
    rng = np.random.default_rng(seed)
    if sat:   # duże dodatnie wagi -> nasycenie potencjału
        W = rng.integers(60, 128, size=(n_in, n_out))
    else:
        W = rng.integers(-128, 128, size=(n_in, n_out))
    rate = rng.uniform(0.05, 0.5)
    spikes = rng.random((n_images, T, n_in)) < rate
    spikes[0, 0] = False                       # krok bez impulsów
    if T > 1:
        spikes[0, 1] = True                    # krok z wszystkimi impulsami
    return W, spikes


def check(cfg_tuple, seed, sat=False, load_via_port=False, v_bits=16):
    n_in, n_out, P, IW, event, lm = cfg_tuple
    W, spikes = make_case(n_in, n_out, seed, sat=sat)
    cfg = LayerCfg(n_in, n_out, th=int(np.random.default_rng(seed).integers(50, 600)),
                   leak_mode=lm, leak_k=3, beta_q=200, v_bits=v_bits)
    hw, cyc, clr = run_layer_sim(W, spikes, cfg, P, IW, event, n_images=spikes.shape[0],
                                 load_via_port=load_via_port)
    ref = ref_run(W, spikes, cfg)
    assert hw.shape == ref.shape
    bad = np.argwhere(hw != ref)
    assert bad.size == 0, f"{cfg_tuple}: niezgodność w (obraz, krok, neuron) {bad[:5].tolist()}"
    # takty
    k = 0
    for im in range(spikes.shape[0]):
        for t in range(spikes.shape[1]):
            NW = ceil(n_in / IW)
            per_word = [int(spikes[im, t, w * IW:(w + 1) * IW].sum()) for w in range(NW)]
            exp = layer_cycles(n_in, n_out, P, IW, event, per_word)
            assert cyc[k] == exp, f"{cfg_tuple}: takty {cyc[k]} != model {exp}"
            k += 1
    assert all(c == clear_cycles(n_out, P) for c in clr), (clr, clear_cycles(n_out, P))
    return int(ref.sum())


def test_configs():
    for i, c in enumerate(CONFIGS):
        check(c, seed=100 + i)


def test_saturation():
    check((40, 12, 4, 8, True, "shift"), seed=7, sat=True, v_bits=12)
    check((40, 12, 2, 8, False, "mul"), seed=8, sat=True, v_bits=12)


def test_weight_port():
    check((20, 6, 2, 8, True, "shift"), seed=9, load_via_port=True)


if __name__ == "__main__":
    for i, c in enumerate(CONFIGS):
        n = check(c, seed=100 + i)
        print("OK", c, f"impulsów wyjściowych: {n}")
    test_saturation()
    print("OK nasycenie")
    test_weight_port()
    print("OK port zapisu wag")
