"""Trening SNN 784 -> H -> 10 (neurony LIF) w snnTorch i eksport wag int8 dla sprzętu.

Użycie:
    python scripts/train_snn.py                     # pełny MNIST (torchvision), jeśli dostępny
    python scripts/train_snn.py --data npz          # zapasowo: data/mnist10k.npz (8000 trening / 2000 test)
    python scripts/train_snn.py --hidden 128 --steps 25 --leak-k 3 --epochs 2
    python scripts/train_snn.py --epochs 5 --eval-each --out-dir wyniki/epoki
        # porównanie epok: wagi i dokładność int8 po każdej epoce, tabela epoki.md

Wynik: weights/snn_q.npz  (W1, W2 int8, TH1, TH2, meta)  +  weights/snn_float.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
import snntorch.functional as SF

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.ref_model import NetQ, LayerCfg, evaluate  # noqa: E402


def load_data(kind):
    raw = os.path.join(ROOT, "data", "MNIST", "raw")
    pliki = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"]
    if kind in ("auto", "torchvision") and all(os.path.exists(os.path.join(raw, f)) for f in pliki):
        from snn.data import _read_idx           # pobrane wcześniej pliki: bez torchvision
        xtr, ytr, xte, yte = (_read_idx(os.path.join(raw, f)) for f in pliki)
        return xtr, ytr.astype(np.int64), xte, yte.astype(np.int64), f"MNIST ({len(xtr)}/{len(xte)})"
    if kind in ("auto", "torchvision"):
        try:
            from torchvision import datasets
            tr = datasets.MNIST(os.path.join(ROOT, "data"), train=True, download=True)
            te = datasets.MNIST(os.path.join(ROOT, "data"), train=False, download=True)
            return (tr.data.reshape(-1, 784).numpy(), tr.targets.numpy(),
                    te.data.reshape(-1, 784).numpy(), te.targets.numpy(),
                    f"MNIST torchvision ({len(tr)}/{len(te)})")
        except Exception as e:  # brak torchvision albo sieci
            if kind == "torchvision":
                raise
            print(f"[info] torchvision MNIST niedostępny ({e.__class__.__name__}); używam data/mnist10k.npz")
    d = np.load(os.path.join(ROOT, "data", "mnist10k.npz"))
    x, y = d["x"], d["y"].astype(np.int64)
    return x[:8000], y[:8000], x[8000:], y[8000:], "mnist10k.npz (8000/2000)"


class Net(nn.Module):
    def __init__(self, hidden, beta):
        super().__init__()
        sg = surrogate.fast_sigmoid(slope=25)
        self.fc1 = nn.Linear(784, hidden, bias=False)
        self.lif1 = snn.Leaky(beta=beta, threshold=1.0, spike_grad=sg, reset_mechanism="subtract")
        self.fc2 = nn.Linear(hidden, 10, bias=False)
        self.lif2 = snn.Leaky(beta=beta, threshold=1.0, spike_grad=sg, reset_mechanism="subtract")

    def forward(self, spk_in):              # spk_in [T, B, 784]
        m1 = self.lif1.init_leaky()
        m2 = self.lif2.init_leaky()
        out = []
        for t in range(spk_in.shape[0]):
            s1, m1 = self.lif1(self.fc1(spk_in[t]), m1)
            s2, m2 = self.lif2(self.fc2(s1), m2)
            out.append(s2)
        return torch.stack(out)             # [T, B, 10]


def rate_encode(xb_u8, T):
    p = xb_u8.float() / 256.0               # to samo prawdopodobieństwo co (r < piksel), r ~ U{0..255}
    return (torch.rand(T, *p.shape) < p).float()


def quantize(W, thr=1.0, w_bits=8):
    qmax = (1 << (w_bits - 1)) - 1
    s = qmax / np.abs(W).max()
    return np.clip(np.round(W * s), -qmax, qmax).astype(np.int8), int(round(thr * s)), s


def zapisz(net, a, beta, float_acc, dname, plik):
    """Kwantyzacja do int8 i zapis wag w formacie dla sprzętu. Zwraca progi (TH1, TH2)."""
    W1 = net.fc1.weight.detach().numpy().T      # [784, H]
    W2 = net.fc2.weight.detach().numpy().T      # [H, 10]
    W1q, TH1, s1 = quantize(W1)
    W2q, TH2, s2 = quantize(W2)
    meta = dict(hidden=a.hidden, steps=a.steps, leak_mode="shift", leak_k=a.leak_k,
                beta=beta, beta_q=int(round(beta * 256)), qbits=8, v_bits=16,
                scale1=s1, scale2=s2, float_acc=float(float_acc), data=dname)
    np.savez(plik, W1=W1q, W2=W2q, TH1=TH1, TH2=TH2, meta=np.array(meta, dtype=object))
    return TH1, TH2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="auto", choices=["auto", "torchvision", "npz"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--leak-k", type=int, default=3, help="beta = 1 - 2^-k")
    ap.add_argument("--epochs", type=int, default=0, help="0 = auto (2 dla 60k, 12 dla 8k)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--n-eval", type=int, default=0, help="obrazy do oceny modelu int, 0 = cały zbiór testowy")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "weights"),
                    help="gdzie zapisać wagi (domyślnie weights/)")
    ap.add_argument("--eval-each", action="store_true",
                    help="po każdej epoce: wagi int8 epokaN.npz + dokładność int8 -> epoki.md")
    a = ap.parse_args()

    wiersze = []
    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    xtr, ytr, xte, yte, dname = load_data(a.data)
    epochs = a.epochs or (2 if len(xtr) > 20000 else 12)
    beta = 1.0 - 2.0 ** -a.leak_k
    print(f"dane: {dname}; ukryte={a.hidden}, T={a.steps}, beta={beta}, epoki={epochs}")

    net = Net(a.hidden, beta)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    loss_fn = SF.ce_rate_loss()
    Xtr, Ytr = torch.tensor(xtr), torch.tensor(ytr)
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(len(Xtr))
        net.train()
        tot = 0.0
        for b in range(0, len(Xtr), a.batch):
            i = perm[b:b + a.batch]
            spk = net(rate_encode(Xtr[i], a.steps))
            loss = loss_fn(spk, Ytr[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        net.eval()
        with torch.no_grad():
            Xte = torch.tensor(xte)
            correct = 0
            for b in range(0, len(Xte), 500):
                c = net(rate_encode(Xte[b:b + 500], a.steps)).sum(0).argmax(1)
                correct += (c.numpy() == yte[b:b + 500]).sum()
        print(f"epoka {ep + 1}: strata {tot / len(Xtr):.4f}, dokładność float {correct / len(xte):.4f} "
              f"({time.time() - t0:.0f} s)")
        if a.eval_each:
            plik = os.path.join(a.out_dir, f"epoka{ep + 1}.npz")
            zapisz(net, a, beta, correct / len(xte), dname, plik)
            acc, evi, evh = evaluate(NetQ.load(plik), xte, yte, a.steps, seed0=1_000_000)
            wiersze.append((ep + 1, tot / len(Xtr), correct / len(xte), acc, evi / a.steps,
                            evh / a.steps, time.time() - t0))
            print(f"   int8: {acc:.4f}")
    float_acc = correct / len(xte)
    if a.eval_each:
        with open(os.path.join(a.out_dir, "epoki.md"), "w", encoding="utf-8") as f:
            f.write(f"# Porównanie liczby epok ({dname}, ukryte={a.hidden}, T={a.steps}, "
                    f"beta={beta}, seed={a.seed})\n\n")
            f.write("Dokładność na pełnym zbiorze testowym. int8 = model bit w bit jak sprzęt "
                    "(wariant V3, kodowanie jak w sweep.py).\n\n")
            f.write("| Epoki | Strata | Dokładność float | Dokładność int8 | Impulsy wej./krok "
                    "| Impulsy ukryte/krok | Czas epoki [s] |\n|---|---|---|---|---|---|---|\n")
            pl = lambda x, n: f"{x:.{n}f}".replace(".", ",")  # noqa: E731
            for e, l, fa, ia, ei, eh, dt in wiersze:
                f.write(f"| {e} | {pl(l, 4)} | {pl(fa * 100, 2)}% | {pl(ia * 100, 2)}% | {ei:.0f} "
                        f"| {pl(eh, 1)} | {dt:.0f} |\n")
        print("zapisano", os.path.join(a.out_dir, "epoki.md"))
        return

    out = os.path.join(a.out_dir, "snn_q.npz")
    TH1, TH2 = zapisz(net, a, beta, float_acc, dname, out)
    torch.save(net.state_dict(), os.path.join(a.out_dir, "snn_float.pt"))
    print(f"zapisano {out}: TH1={TH1}, TH2={TH2}")

    q = NetQ.load(out)
    n = len(xte) if a.n_eval <= 0 else min(a.n_eval, len(xte))
    acc, evi, evh = evaluate(q, xte, yte, a.steps, seed0=1_000_000, n=n)
    print(f"model int8 (bit w bit jak sprzęt), {n} obrazów: dokładność {acc:.4f}; "
          f"średnio {evi / a.steps:.0f} impulsów wej./krok, {evh / a.steps:.1f} ukrytych/krok")


if __name__ == "__main__":
    main()
