"""Cykl ulepszania (L06): warianty porównane liczbami.

Dokładność liczy model referencyjny int (bit w bit jak sprzęt), takty — model taktów
zweryfikowany symulacją MyHDL (tests/test_layer.py, tests/test_net.py).

    python scripts/sweep.py                  # pełny zbiór testowy MNIST (10 000)
    python scripts/sweep.py --n 1000         # szybciej, pierwsze 1000 obrazów
    python scripts/sweep.py --data npz       # zapasowy zbiór (2000)
-> wyniki/sweep.md
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.ref_model import NetQ, run_net_batch, iter_batches  # noqa: E402
from snn.cycles import word_counts, net_cycles_arr  # noqa: E402
from snn.data import load_test, add_data_arg, select  # noqa: E402

F_CLK = 100e6   # zakładany zegar do przeliczenia na czas (Z-7020, do potwierdzenia w Vivado)
SEED0 = 1_000_000


def n_(x):
    return f"{x:,.0f}".replace(",", " ")


def simulate(net, X, Y, T, IW, label, seed0=SEED0):
    """Jedno przejście modelu int po zbiorze (partiami). Zapamiętuje liczby impulsów
    w słowach, żeby policzyć takty dla dowolnego P / trybu bez ponownej symulacji."""
    ok = 0
    w_in, w_hid = [], []
    for i, sp, y in iter_batches(X, Y, T, seed0, label=label):
        counts, hid = run_net_batch(net, sp)
        ok += int((counts.argmax(1) == y).sum())
        w_in.append(word_counts(sp, IW))
        w_hid.append(word_counts(hid, IW))
    return dict(acc=ok / len(X), w_in=np.concatenate(w_in), w_hid=np.concatenate(w_hid), T=T,
                n_in=net.cfg1.n_in, H=net.cfg1.n_out, O=net.cfg2.n_out)


def cycles(sim, P1, P2, IW, event):
    """Takty na obraz [n] dla zapamiętanej symulacji."""
    return net_cycles_arr(sim["w_in"], sim["w_hid"], sim["n_in"], sim["H"], sim["O"],
                          P1, P2, IW, event)


def adds(sim, event):
    if not event:
        return sim["T"] * (sim["n_in"] * sim["H"] + sim["H"] * sim["O"])
    ei = sim["w_in"].sum((1, 2))
    eh = sim["w_hid"].sum((1, 2))
    return float(np.mean(ei * sim["H"] + eh * sim["O"]))


def main():
    ap = argparse.ArgumentParser()
    add_data_arg(ap)
    ap.add_argument("--IW", type=int, default=32)
    ap.add_argument("--weights", default=os.path.join(ROOT, "weights", "snn_q.npz"))
    a = ap.parse_args()
    X, Y, dname = load_test(a.data)
    X, Y = select(X, Y, a.start, a.n)
    net_s = NetQ.load(a.weights, leak_mode="shift")
    net_m = NetQ.load(a.weights, leak_mode="mul")
    T0 = int(net_s.meta["steps"])
    lines = []
    out = lambda s="": (print(s), lines.append(s))  # noqa: E731

    print(f"zbiór: {dname}, obrazów: {len(X)}", file=sys.stderr)
    sims = {}

    def sim(leak, T):
        if (leak, T) not in sims:
            sims[(leak, T)] = simulate(net_s if leak == "shift" else net_m, X, Y, T, a.IW,
                                       f"{leak}, T={T}", seed0=SEED0 + a.start)
        return sims[(leak, T)]

    out(f"# Wyniki wariantów ({dname}, ocenianych obrazów: {len(X)}, IW = {a.IW})\n")
    out(f"Wagi trenowane na: {net_s.meta.get('data', '?')}; dokładność float po treningu: "
        f"{net_s.meta['float_acc']:.4f}.\n")
    out("Takty = obliczenia obu warstw na obraz (bez transferu wejścia); czas przy "
        f"{F_CLK / 1e6:.0f} MHz.\n")

    variants = [
        ("V0 punkt odniesienia: gęsto, P=1, upływ z mnożeniem", "mul", T0, 1, 1, False),
        ("V1 + zdarzeniowo (tylko aktywne wejścia)", "mul", T0, 1, 1, True),
        ("V2 + upływ jako przesunięcie (0 DSP)", "shift", T0, 1, 1, True),
        ("V3 + 8 neuronów równolegle (P1=8, P2=10)", "shift", T0, 8, 10, True),
        ("V4 + mniej kroków czasu (T=15)", "shift", 15, 8, 10, True),
        ("V5 + mniej kroków czasu (T=10)", "shift", 10, 8, 10, True),
    ]
    out("## Cykl ulepszania (jedna zmiana na wariant)\n")
    out("| Wariant | T | Dokładność | Takty/obraz (śr.) | Takty max | Czas/obraz [µs] | Dodawania/obraz |")
    out("|---|---|---|---|---|---|---|")
    for name, leak, T, P1, P2, ev in variants:
        s = sim(leak, T)
        c = cycles(s, P1, P2, a.IW, ev)
        out(f"| {name} | {T} | {s['acc']:.4f} | {n_(c.mean())} | {n_(c.max())} | "
            f"{n_(c.mean() / F_CLK * 1e6)} | {n_(adds(s, ev))} |")
    s = sim("shift", T0)
    ev_in = s["w_in"].sum((1, 2)).mean() / T0
    ev_hid = s["w_hid"].sum((1, 2)).mean() / T0
    out(f"\nŚrednio {ev_in:.0f} z 784 wejść aktywnych na krok ({ev_in / 784:.1%}), "
        f"{ev_hid:.1f} z {s['H']} neuronów ukrytych.\n")

    out("## Równoległość P1 (warstwa 1; zdarzeniowo, upływ shift, T = %d)\n" % T0)
    out("| P1 | G = 128/P1 | Takty/obraz (śr.) | Przyspieszenie wobec P1=1 |")
    out("|---|---|---|---|")
    base = None
    for P1 in [1, 2, 4, 8, 16, 32, 64, 128]:
        c = cycles(s, P1, 10, a.IW, True).mean()
        base = base or c
        out(f"| {P1} | {s['H'] // P1} | {n_(c)} | {base / c:.1f}× |")

    out("\n## Dokładność w funkcji liczby kroków czasu T (upływ shift)\n")
    out("| T | Dokładność | Takty/obraz (P1=8) |")
    out("|---|---|---|")
    for T in [1, 2, 3, 5, 8, 10, 15, 20, 25, 30]:
        st = sim("shift", T)
        out(f"| {T} | {st['acc']:.4f} | {n_(cycles(st, 8, 10, a.IW, True).mean())} |")

    os.makedirs(os.path.join(ROOT, "wyniki"), exist_ok=True)
    with open(os.path.join(ROOT, "wyniki", "sweep.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
