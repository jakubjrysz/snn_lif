"""Takty i operacje na obraz w zależności od liczby impulsów (kryterium z arkusza).

    python scripts/plot_events.py            (pełny zbiór testowy; --n 500 = szybciej)     -> wyniki/takty_vs_impulsy.png, .csv
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.ref_model import NetQ, run_net_batch, iter_batches  # noqa: E402
from snn.cycles import word_counts, net_cycles_arr  # noqa: E402
from snn.data import load_test, add_data_arg, select  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    add_data_arg(ap)
    ap.add_argument("--P1", type=int, default=8)
    ap.add_argument("--IW", type=int, default=32)
    a = ap.parse_args()
    net = NetQ.load(os.path.join(ROOT, "weights", "snn_q.npz"))
    T = int(net.meta["steps"])
    X, Y, dname = load_test(a.data)
    X, _ = select(X, Y, a.start, a.n)
    print(f"zbiór: {dname}, obrazów: {len(X)}")
    rows = []
    for i, sp, y in iter_batches(X, np.zeros(len(X)), T, 1_000_000 + a.start, label="obrazy"):
        _, hid = run_net_batch(net, sp)
        wi, wh = word_counts(sp, a.IW), word_counts(hid, a.IW)
        ce = net_cycles_arr(wi, wh, 784, 128, 10, a.P1, 10, a.IW, True)
        cd = net_cycles_arr(wi, wh, 784, 128, 10, a.P1, 10, a.IW, False)
        ei, eh = sp.sum((1, 2)), hid.sum((1, 2))
        rows.append(np.stack([ei, eh, ce, cd, ei * 128 + eh * 10], 1))
    R = np.concatenate(rows)
    os.makedirs(os.path.join(ROOT, "wyniki"), exist_ok=True)
    np.savetxt(os.path.join(ROOT, "wyniki", "takty_vs_impulsy.csv"), R, fmt="%d", delimiter=",",
               header="impulsy_wej,impulsy_ukryte,takty_zdarzeniowo,takty_gesto,dodawania", comments="")

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    ax.scatter(R[:, 0], R[:, 2] / 1e3, s=8, alpha=0.6, label=f"zdarzeniowo (P1={a.P1})")
    ax.scatter(R[:, 0], R[:, 3] / 1e3, s=8, alpha=0.6, label=f"gęsto (P1={a.P1})")
    ax.set_xlabel(f"impulsy wejściowe na obraz (T = {T})")
    ax.set_ylabel("tys. taktów na obraz")
    ax.set_title("Koszt obrazu a liczba impulsów")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "wyniki", "takty_vs_impulsy.png"))
    k, b = np.polyfit(R[:, 0], R[:, 2], 1)
    print(f"zdarzeniowo: takty ≈ {k:.1f} * impulsy_wej + {b:.0f}; gęsto: stałe {R[0, 3]:.0f}")


if __name__ == "__main__":
    main()
