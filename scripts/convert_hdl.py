"""Konwersja MyHDL -> Verilog / VHDL (do Vivado/Vitis albo yosys).

    python scripts/convert_hdl.py                          # warstwa 1 (784x128, P=8) + cała sieć
    python scripts/convert_hdl.py --P1 16 --event 0 --leak mul --hdl VHDL

Wyniki w hdl_out/. Wagi z weights/snn_q.npz trafiają jako wartości początkowe pamięci
(initial_values=not a.no_init), więc Vivado zainicjalizuje BRAM bez osobnego pliku .mem.
"""
import argparse
import os
import sys
from math import ceil

from myhdl import Signal, intbv, ResetSignal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.lif_layer import lif_layer  # noqa: E402
from snn.snn_net import snn_net  # noqa: E402
from snn.ref_model import NetQ  # noqa: E402


def layer_ports(n_in, n_out, P, IW):
    G = n_out // P
    NW = ceil(n_in / IW)
    clk = Signal(bool(0))
    rst = ResetSignal(0, active=1, isasync=False)
    start, clear, busy, done, w_we = [Signal(bool(0)) for _ in range(5)]
    in_raddr = Signal(intbv(0, min=0, max=max(NW, 2)))
    in_rdata = Signal(intbv(0)[IW:])
    out_spk = Signal(intbv(0)[n_out:])
    w_lane = Signal(intbv(0, min=0, max=max(P, 2)))
    w_addr = Signal(intbv(0, min=0, max=max(n_in * G, 2)))
    w_data = Signal(intbv(0, min=-128, max=128))
    return (clk, rst, start, clear, busy, done, in_raddr, in_rdata, out_spk,
            w_we, w_lane, w_addr, w_data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--P1", type=int, default=8)
    ap.add_argument("--P2", type=int, default=10)
    ap.add_argument("--IW", type=int, default=32)
    ap.add_argument("--event", type=int, default=1)
    ap.add_argument("--leak", default="shift", choices=["shift", "mul"])
    ap.add_argument("--hdl", default="Verilog", choices=["Verilog", "VHDL"])
    ap.add_argument("--what", default="both", choices=["layer", "net", "both"])
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "snn_q.npz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "hdl_out"))
    ap.add_argument("--no-init", action="store_true",
                    help="bez wartości początkowych pamięci (wagi ładowane portem w_*; szybsza synteza)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net = NetQ.load(a.weights, leak_mode=a.leak)
    W1, W2 = net.W1.tolist(), net.W2.tolist()
    common = dict(LEAK_MODE=a.leak, LEAK_K=net.cfg1.leak_k, BETA_Q=net.cfg1.beta_q,
                  QBITS=net.cfg1.qbits, V_BITS=net.cfg1.v_bits, EVENT=bool(a.event))
    tag = f"P{a.P1}_{'ev' if a.event else 'dense'}_{a.leak}" + ("_noinit" if a.no_init else "")

    if a.what in ("layer", "both"):
        ports = layer_ports(net.cfg1.n_in, net.cfg1.n_out, a.P1, a.IW)
        inst = lif_layer(*ports, N_IN=net.cfg1.n_in, N_OUT=net.cfg1.n_out, P=a.P1, IW=a.IW,
                         TH=net.cfg1.th, w_init=W1, **common)
        name = f"lif_layer1_{tag}"
        inst.convert(hdl=a.hdl, path=a.out, name=name, initial_values=not a.no_init)
        print("zapisano", os.path.join(a.out, name))

    if a.what in ("net", "both"):
        NW1 = ceil(net.cfg1.n_in / a.IW)
        clk = Signal(bool(0))
        rst = ResetSignal(0, active=1, isasync=False)
        start, clear, busy, done, in_we = [Signal(bool(0)) for _ in range(5)]
        in_waddr = Signal(intbv(0, min=0, max=max(NW1, 2)))
        in_wdata = Signal(intbv(0)[a.IW:])
        out_spk = Signal(intbv(0)[net.cfg2.n_out:])
        cnt_sel = Signal(intbv(0, min=0, max=net.cfg2.n_out))
        cnt_out = Signal(intbv(0)[8:])
        inst = snn_net(clk, rst, start, clear, busy, done, in_we, in_waddr, in_wdata, out_spk,
                       cnt_sel, cnt_out, W1, W2, net.cfg1.th, net.cfg2.th, P1=a.P1, P2=a.P2,
                       IW=a.IW, **common)
        name = f"snn_net_{tag}"
        inst.convert(hdl=a.hdl, path=a.out, name=name, initial_values=not a.no_init)
        print("zapisano", os.path.join(a.out, name))


if __name__ == "__main__":
    main()
