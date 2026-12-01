"""Wczytywanie zbioru testowego MNIST.

source:
  "auto"        -> pełny zbiór testowy MNIST (10 000) z torchvision, jeśli jest w data/MNIST
                   albo da się go pobrać; inaczej zapasowy data/mnist10k.npz [8000:]
  "torchvision" -> tylko torchvision (błąd, jeśli się nie da)
  "npz"         -> zapasowy zbiór: data/mnist10k.npz, obrazy 8000..9999
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_test(source="auto"):
    if source in ("auto", "torchvision"):
        try:
            from torchvision import datasets
            te = datasets.MNIST(os.path.join(ROOT, "data"), train=False, download=True)
            return (te.data.reshape(-1, 784).numpy().astype(np.uint8),
                    te.targets.numpy().astype(np.int64), f"MNIST test ({len(te)})")
        except Exception as e:
            if source == "torchvision":
                raise
            print(f"[info] torchvision MNIST niedostępny ({e.__class__.__name__}); "
                  f"używam data/mnist10k.npz [8000:]")
    d = np.load(os.path.join(ROOT, "data", "mnist10k.npz"))
    return d["x"][8000:], d["y"][8000:].astype(np.int64), "mnist10k.npz [8000:] (2000)"


def add_data_arg(ap):
    ap.add_argument("--data", default="auto", choices=["auto", "torchvision", "npz"],
                    help="zbiór testowy (domyślnie pełny MNIST test z torchvision)")
    ap.add_argument("--n", type=int, default=0, help="liczba obrazów testowych, 0 = wszystkie")
    ap.add_argument("--start", type=int, default=0, help="indeks pierwszego obrazu")


def select(X, Y, start, n):
    end = len(X) if n <= 0 else min(len(X), start + n)
    return X[start:end], Y[start:end]
