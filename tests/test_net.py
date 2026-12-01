"""Symulacja całej sieci (snn_net) na obrazach MNIST: porównanie bit w bit z modelem
referencyjnym (impulsy wyjściowe w każdym kroku, liczniki, klasa) + takty na obraz.

    python tests/test_net.py --n 20 --P1 8 --event 1
"""
import argparse
import os
import sys
import time
from math import ceil

import numpy as np
from myhdl import block, Signal, intbv, ResetSignal, always, instance, delay, StopSimulation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.snn_net import snn_net  # noqa: E402
from snn.ref_model import NetQ, encode_rate, run_net, classify  # noqa: E402
from snn.cycles import net_image_cycles  # noqa: E402
from snn.data import load_test  # noqa: E402
from tests.test_layer import pack_words  # noqa: E402


def sim_net(net: NetQ, images, T, P1, P2, IW, event, leak_mode, seed0):
    W1, W2 = net.W1.tolist(), net.W2.tolist()
    N_IN = net.cfg1.n_in
    N_O = net.cfg2.n_out
    NW1 = ceil(N_IN / IW)
    res = {"spk": [], "cnt": [], "cyc": []}

    @block
    def tb():
        clk = Signal(bool(0))
        rst = ResetSignal(0, active=1, isasync=False)
        start, clear, busy, done, in_we = [Signal(bool(0)) for _ in range(5)]
        in_waddr = Signal(intbv(0, min=0, max=max(NW1, 2)))
        in_wdata = Signal(intbv(0)[IW:])
        out_spk = Signal(intbv(0)[N_O:])
        cnt_sel = Signal(intbv(0, min=0, max=N_O))
        cnt_out = Signal(intbv(0)[8:])
        dut = snn_net(clk, rst, start, clear, busy, done, in_we, in_waddr, in_wdata, out_spk,
                      cnt_sel, cnt_out, W1, W2, net.cfg1.th, net.cfg2.th, P1=P1, P2=P2, IW=IW,
                      LEAK_MODE=leak_mode, LEAK_K=net.cfg1.leak_k, BETA_Q=net.cfg1.beta_q,
                      QBITS=net.cfg1.qbits, V_BITS=net.cfg1.v_bits, EVENT=event)

        @always(delay(5))
        def clkgen():
            clk.next = not clk

        @instance
        def drive():
            rst.next = 1
            yield clk.posedge
            yield clk.posedge
            rst.next = 0
            for k, img in enumerate(images):
                clear.next = 1
                yield clk.posedge
                clear.next = 0
                while not done:
                    yield clk.posedge
                spikes = encode_rate(img, T, seed0 + k)
                steps, cyc = [], 0
                for t in range(T):
                    for a, w in enumerate(pack_words(spikes[t], IW)):   # transfer hosta (DMA)
                        in_we.next = 1
                        in_waddr.next = a
                        in_wdata.next = w
                        yield clk.posedge
                    in_we.next = 0
                    start.next = 1
                    yield clk.posedge
                    start.next = 0
                    n = 1
                    while not done:
                        yield clk.posedge
                        n += 1
                    cyc += n
                    v = int(out_spk.val)
                    steps.append([(v >> j) & 1 for j in range(N_O)])
                yield clk.posedge                       # liczniki aktualizują się z done
                cnts = []
                for j in range(N_O):
                    cnt_sel.next = j
                    yield delay(1)
                    cnts.append(int(cnt_out.val))
                res["spk"].append(steps)
                res["cnt"].append(cnts)
                res["cyc"].append(cyc)
            raise StopSimulation

        return dut, clkgen, drive

    tb().run_sim(quiet=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="liczba obrazów (symulacja ~12 s/obraz)")
    ap.add_argument("--start", type=int, default=0, help="indeks pierwszego obrazu testowego")
    ap.add_argument("--data", default="auto", choices=["auto", "torchvision", "npz"])
    ap.add_argument("--T", type=int, default=0, help="0 = jak w treningu")
    ap.add_argument("--P1", type=int, default=8)
    ap.add_argument("--P2", type=int, default=10)
    ap.add_argument("--IW", type=int, default=32)
    ap.add_argument("--event", type=int, default=1)
    ap.add_argument("--leak", default="shift", choices=["shift", "mul"])
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "snn_q.npz"))
    a = ap.parse_args()

    net = NetQ.load(a.weights, leak_mode=a.leak)
    T = a.T or int(net.meta["steps"])
    Xa, Ya, dname = load_test(a.data)
    X, Y = Xa[a.start:a.start + a.n], Ya[a.start:a.start + a.n]
    a.n = len(X)
    seed0 = 1_000_000 + a.start          # te same impulsy co w sweep.py dla tych obrazów

    t0 = time.time()
    res = sim_net(net, X, T, a.P1, a.P2, a.IW, bool(a.event), a.leak, seed0)
    dt = time.time() - t0

    ok_bits = ok_hw = ok_ref = ok_cyc = 0
    for k in range(a.n):
        sp = encode_rate(X[k], T, seed0 + k)
        counts, log = run_net(net, sp)
        exp = net_image_cycles(sp, log, net.cfg1.n_out, net.cfg2.n_out, a.P1, a.P2, a.IW, bool(a.event))
        ok_cyc += exp == res["cyc"][k]
        if exp != res["cyc"][k]:
            print(f"obraz {k}: takty sim {res['cyc'][k]} != model {exp}")
        ref_spk = np.array(log["spk_out"], dtype=int)
        hw_spk = np.array(res["spk"][k])
        same = np.array_equal(ref_spk, hw_spk) and list(np.minimum(counts, 255)) == res["cnt"][k]
        ok_bits += same
        ok_hw += int(np.argmax(res["cnt"][k])) == Y[k]
        ok_ref += classify(counts) == Y[k]
        if not same:
            print(f"obraz {k}: NIEZGODNOŚĆ ref {counts.tolist()} hw {res['cnt'][k]}")
    print(f"zbiór: {dname}, obrazy {a.start}..{a.start + a.n - 1}")
    print(f"konfiguracja: P1={a.P1}, P2={a.P2}, IW={a.IW}, event={bool(a.event)}, leak={a.leak}, T={T}")
    print(f"zgodność bit w bit: {ok_bits}/{a.n}; model taktów zgodny: {ok_cyc}/{a.n}")
    print(f"dokładność: sprzęt {ok_hw}/{a.n}, model int {ok_ref}/{a.n}")
    print(f"takty obliczeń na obraz: śr. {np.mean(res['cyc']):.0f} (min {min(res['cyc'])}, max {max(res['cyc'])})")
    print(f"czas symulacji: {dt:.1f} s")
    assert ok_bits == a.n and ok_cyc == a.n


if __name__ == "__main__":
    main()
