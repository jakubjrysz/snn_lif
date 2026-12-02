"""Pokaz działania pełnej sieci 784 -> 128 -> 10 z ulepszeniami (symulacja sprzętu MyHDL).

Wypisuje:
  1. obraz cyfry w terminalu,
  2. aktywność w każdym kroku: ile pikseli mrugnęło, ile neuronów ukrytych strzeliło,
  3. impulsy 10 neuronów wyjściowych krok po kroku (| = strzał) i liczniki,
  4. rozpoznaną cyfrę i zgodność sprzęt = model,
  5. takty na ten obraz: wariant bazowy kontra ulepszenia (co dało każde ulepszenie).

    python scripts/demo.py               # obraz testowy nr 0
    python scripts/demo.py --nr 5
    python scripts/demo.py --cyfra 4     # pierwszy obraz z cyfrą 4
    python scripts/demo.py --P1 16 --event 0   # inna konfiguracja sprzętu
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.ref_model import NetQ, encode_rate, run_net, classify  # noqa: E402
from snn.cycles import net_image_cycles  # noqa: E402
from snn.data import load_test  # noqa: E402
from tests.test_net import sim_net  # noqa: E402

ODCIENIE = " .:-=+*#%@"
F_CLK = 100e6
SEED0 = 1_000_000          # to samo kodowanie co w sweep.py i test_net.py


def pokaz_obraz(obraz):
    for r in range(28):
        print("   " + "".join(ODCIENIE[min(9, int(p) * 10 // 256)] * 2
                              for p in obraz[r * 28:(r + 1) * 28]))


def n_(x):
    return f"{x:,.0f}".replace(",", " ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nr", type=int, default=0, help="numer obrazu testowego")
    ap.add_argument("--cyfra", type=int, default=None, help="pierwszy obraz z tą cyfrą od --nr")
    ap.add_argument("--P1", type=int, default=8, help="neurony liczone naraz w warstwie 1")
    ap.add_argument("--P2", type=int, default=10, help="neurony liczone naraz w warstwie 2")
    ap.add_argument("--event", type=int, default=1, help="1 = pomijanie wejść bez impulsu")
    ap.add_argument("--leak", default="shift", choices=["shift", "mul"])
    ap.add_argument("--data", default="auto", choices=["auto", "torchvision", "npz"])
    a = ap.parse_args()

    net = NetQ.load(os.path.join(ROOT, "weights", "snn_q.npz"), leak_mode=a.leak)
    T = int(net.meta["steps"])
    X, Y, dname = load_test(a.data)
    nr = a.nr
    if a.cyfra is not None:
        nr = next(k for k in range(a.nr, len(Y)) if Y[k] == a.cyfra)
    obraz, prawda = X[nr], int(Y[nr])
    seed = SEED0 + nr

    print(f"\nObraz testowy nr {nr} ze zbioru {dname} (prawdziwa cyfra: {prawda})\n")
    pokaz_obraz(obraz)

    print(f"\nSymuluję sprzęt (MyHDL): P1={a.P1}, P2={a.P2}, "
          f"{'zdarzeniowo' if a.event else 'gęsto'}, upływ {a.leak}...")
    t0 = time.time()
    res = sim_net(net, [obraz], T, a.P1, a.P2, 32, bool(a.event), a.leak, seed)
    dt = time.time() - t0
    hw = np.array(res["spk"][0])                       # [T, 10]
    licz_hw = np.array(res["cnt"][0])

    spikes = encode_rate(obraz, T, seed)
    licz_m, log = run_net(net, spikes)
    zgodne = (np.array_equal(hw, np.array(log["spk_out"], dtype=int))
              and list(np.minimum(licz_m, 255)) == res["cnt"][0])

    print(f"\nAktywność w krokach czasu (z {spikes.shape[1]} pikseli i "
          f"{net.cfg1.n_out} neuronów ukrytych):\n")
    print("   krok      " + "".join(f"{t + 1:>4}" for t in range(T)))
    print("   piksele   " + "".join(f"{v:>4}" for v in log["ev_in"]))
    print("   ukryte    " + "".join(f"{v:>4}" for v in log["ev_hid"]))

    print(f"\nImpulsy neuronów wyjściowych (| strzał, . cisza):\n")
    print("   cyfra  " + "".join(str((t + 1) % 10) for t in range(T)) + "   impulsy")
    zwyciezca = int(np.argmax(licz_hw))
    for j in range(10):
        rzad = "".join("|" if hw[t, j] else "." for t in range(T))
        znak = "  <-- najwięcej" if j == zwyciezca else ""
        print(f"     {j}    {rzad}   {licz_hw[j]:2d} {'#' * int(licz_hw[j])}{znak}")

    print(f"\nRozpoznana cyfra (sprzęt): {zwyciezca}   prawdziwa: {prawda}   "
          f"{'TRAFIONE' if zwyciezca == prawda else 'POMYŁKA'}")
    print(f"Model w Pythonie:          {classify(licz_m)}")
    print(f"Sprzęt = model w każdym kroku: {'TAK' if zgodne else 'NIE'}")

    # takty: zmierzone w symulacji + policzone modelem taktów dla wariantów z cyklu ulepszania
    H, O = net.cfg1.n_out, net.cfg2.n_out
    warianty = [
        ("V0 bazowy: gęsto, 1 neuron naraz", 1, 1, False),
        ("V1 + pomijanie wejść bez impulsu", 1, 1, True),
        (f"V3 + {a.P1} neuronów naraz (P1={a.P1}, P2={a.P2})", a.P1, a.P2, True),
    ]
    print(f"\nTakty na ten obraz (T = {T}):\n")
    base = None
    for nazwa, p1, p2, ev in warianty:
        c = net_image_cycles(spikes, log, H, O, p1, p2, 32, ev)
        base = base or c
        print(f"   {nazwa:<44} {n_(c):>10}  ({c / F_CLK * 1e3:6.2f} ms)  {base / c:5.1f}x")
    print(f"\n   zmierzone w symulacji ({'zdarzeniowo' if a.event else 'gęsto'}, P1={a.P1}): "
          f"{n_(res['cyc'][0])} taktów")
    print(f"   czas symulacji: {dt:.0f} s")


if __name__ == "__main__":
    main()
