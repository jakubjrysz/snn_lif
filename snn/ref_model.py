"""Model referencyjny (bit w bit) sieci impulsowej LIF w arytmetyce całkowitej.

Ten sam algorytm co sprzęt w ``lif_layer.py``:

  faza ACC  : dla każdego impulsu wejściowego i (rosnąco): v[j] = sat(v[j] + W[i, j])
  faza FIRE : spk[j] = v[j] > TH
              v[j]   = sat(leak(v[j]) - spk[j] * TH)        (reset przez odejmowanie)

co odpowiada snntorch.Leaky(reset_mechanism="subtract"):
  mem_t = beta * mem_{t-1} - spk_{t-1} * thr + W x_t ,   spk_t = H(mem_t - thr)

leak(v):
  "shift": v - (v >>> k)            (beta = 1 - 2^-k, bez mnożenia)
  "mul"  : (v * BETA_Q) >>> QBITS   (beta = BETA_Q / 2^QBITS, jedna mnożarka na tor)
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class LayerCfg:
    n_in: int
    n_out: int
    th: int                      # próg (całkowity)
    leak_mode: str = "shift"     # "shift" | "mul"
    leak_k: int = 3              # dla "shift": beta = 1 - 2^-k
    beta_q: int = 224            # dla "mul":  beta = beta_q / 2^qbits
    qbits: int = 8
    w_bits: int = 8
    v_bits: int = 16

    @property
    def vmin(self):
        return -(1 << (self.v_bits - 1))

    @property
    def vmax(self):
        return (1 << (self.v_bits - 1)) - 1


def leak(v, cfg: LayerCfg):
    v = np.asarray(v, dtype=np.int64)
    if cfg.leak_mode == "shift":
        return v - (v >> cfg.leak_k)          # >> na int64 w NumPy = przesunięcie arytmetyczne
    if cfg.leak_mode == "mul":
        return (v * cfg.beta_q) >> cfg.qbits
    raise ValueError(cfg.leak_mode)


def sat(x, cfg: LayerCfg):
    return np.clip(x, cfg.vmin, cfg.vmax)


def acc_phase(v, s_in, W, cfg: LayerCfg):
    """Faza ACC dla jednego obrazu: v [n_out], s_in bool [n_in].
    Sumowanie z nasyceniem po każdym dodaniu, w kolejności rosnących indeksów wejść
    (tak jak w sprzęcie). Szybka ścieżka, gdy nasycenie jest niemożliwe."""
    idx = np.flatnonzero(s_in)
    if idx.size == 0:
        return v.copy()
    Wa = W[idx].astype(np.int64)
    pos = np.maximum(Wa, 0).sum(0)
    neg = np.minimum(Wa, 0).sum(0)
    if np.all(v + pos <= cfg.vmax) and np.all(v + neg >= cfg.vmin):
        return v + Wa.sum(0)
    out = v.copy()
    for row in Wa:
        out = sat(out + row, cfg)
    return out


def fire_phase(v, cfg: LayerCfg):
    spk = v > cfg.th
    v_new = sat(leak(v, cfg) - spk.astype(np.int64) * cfg.th, cfg)
    return spk, v_new


def layer_step(v, s_in, W, cfg: LayerCfg):
    v = acc_phase(v, s_in, W, cfg)
    return fire_phase(v, cfg)


# --------------------------------------------------------------------------- kodowanie
def encode_rate(img_u8, T, seed):
    """Kodowanie częstotliwościowe (rate coding) po stronie hosta:
    spike[t, i] = (r < piksel), r ~ U{0..255}. Deterministyczne dla danego seed."""
    rng = np.random.default_rng(seed)
    r = rng.integers(0, 256, size=(T, img_u8.size), dtype=np.uint16)
    return r < img_u8.reshape(1, -1)


# --------------------------------------------------------------------------- sieć
@dataclass
class NetQ:
    W1: np.ndarray               # [784, H] int8
    W2: np.ndarray               # [H, 10]  int8
    cfg1: LayerCfg
    cfg2: LayerCfg
    meta: dict = field(default_factory=dict)

    @staticmethod
    def load(path, leak_mode=None):
        d = np.load(path, allow_pickle=True)
        meta = d["meta"].item()
        kw = dict(leak_mode=leak_mode or meta.get("leak_mode", "shift"),
                  leak_k=int(meta["leak_k"]), beta_q=int(meta["beta_q"]),
                  qbits=int(meta["qbits"]), v_bits=int(meta.get("v_bits", 16)))
        W1, W2 = d["W1"].astype(np.int64), d["W2"].astype(np.int64)
        c1 = LayerCfg(W1.shape[0], W1.shape[1], int(d["TH1"]), **kw)
        c2 = LayerCfg(W2.shape[0], W2.shape[1], int(d["TH2"]), **kw)
        return NetQ(W1, W2, c1, c2, meta)


def run_net(net: NetQ, spikes_in):
    """spikes_in: bool [T, 784]. Zwraca (liczniki impulsów wyjścia [10], log)."""
    T = spikes_in.shape[0]
    v1 = np.zeros(net.cfg1.n_out, np.int64)
    v2 = np.zeros(net.cfg2.n_out, np.int64)
    counts = np.zeros(net.cfg2.n_out, np.int64)
    log = {"ev_in": [], "ev_hid": [], "spk_hid": [], "spk_out": []}
    for t in range(T):
        s1, v1 = layer_step(v1, spikes_in[t], net.W1, net.cfg1)
        s2, v2 = layer_step(v2, s1, net.W2, net.cfg2)
        counts += s2
        log["ev_in"].append(int(spikes_in[t].sum()))
        log["ev_hid"].append(int(s1.sum()))
        log["spk_hid"].append(s1)
        log["spk_out"].append(s2)
    return counts, log


def classify(counts):
    return int(np.argmax(counts))      # remis -> najniższy indeks (tak samo liczy host)


def evaluate(net: NetQ, X, Y, T, seed0=0, n=None):
    """Dokładność i średnia liczba impulsów (wejście, ukryte) na obraz; liczone partiami."""
    n = len(X) if n is None else n
    ok = ev_in = ev_hid = 0
    for i, sp, y in iter_batches(X[:n], Y[:n], T, seed0, label="ocena"):
        counts, hid = run_net_batch(net, sp)
        ok += int((counts.argmax(1) == y).sum())
        ev_in += int(sp.sum())
        ev_hid += int(hid.sum())
    return ok / n, ev_in / n, ev_hid / n


# --------------------------------------------------------------------------- wersja wsadowa
def acc_phase_batch(V, S, Wf, W, cfg: LayerCfg):
    """Faza ACC dla wielu obrazów naraz: V [B, n_out], S bool [B, n_in].
    Wynik identyczny z acc_phase (sprawdzane w tests/test_ref_batch.py). Mnożenie macierzy
    w float64 jest dokładne, bo sumy są liczbami całkowitymi << 2^53."""
    Sf = S.astype(np.float64)
    tot = (Sf @ Wf[0]).astype(np.int64)
    pos = (Sf @ Wf[1]).astype(np.int64)
    neg = (Sf @ Wf[2]).astype(np.int64)
    out = V + tot
    risky = ~np.all((V + pos <= cfg.vmax) & (V + neg >= cfg.vmin), axis=1)
    for b in np.flatnonzero(risky):          # możliwe nasycenie -> dokładnie, po kolei
        out[b] = acc_phase(V[b], S[b], W, cfg)
    return out


def _wf(W):
    W = W.astype(np.int64)
    return (W.astype(np.float64), np.maximum(W, 0).astype(np.float64),
            np.minimum(W, 0).astype(np.float64))


def run_net_batch(net: NetQ, spikes):
    """spikes: bool [B, T, n_in]. Zwraca (liczniki [B, n_out], impulsy ukryte [B, T, H])."""
    B, T, _ = spikes.shape
    Wf1, Wf2 = _wf(net.W1), _wf(net.W2)
    v1 = np.zeros((B, net.cfg1.n_out), np.int64)
    v2 = np.zeros((B, net.cfg2.n_out), np.int64)
    counts = np.zeros((B, net.cfg2.n_out), np.int64)
    hid = np.zeros((B, T, net.cfg1.n_out), bool)
    for t in range(T):
        v1 = acc_phase_batch(v1, spikes[:, t], Wf1, net.W1, net.cfg1)
        s1, v1 = fire_phase(v1, net.cfg1)
        v2 = acc_phase_batch(v2, s1, Wf2, net.W2, net.cfg2)
        s2, v2 = fire_phase(v2, net.cfg2)
        counts += s2
        hid[:, t] = s1
    return counts, hid


def encode_batch(X, T, seed0):
    return np.stack([encode_rate(X[k], T, seed0 + k) for k in range(len(X))])


def iter_batches(X, Y, T, seed0, batch=500, label="", quiet=False):
    """Przechodzi zbiór partiami; zwraca (spikes, liczniki, impulsy ukryte, Y) dla każdej
    partii i wypisuje postęp."""
    import sys
    import time
    t0 = time.time()
    n = len(X)
    for i in range(0, n, batch):
        yield i, encode_batch(X[i:i + batch], T, seed0 + i), Y[i:i + batch]
        if not quiet:
            done = min(i + batch, n)
            print(f"\r   {label} {done}/{n} ({time.time() - t0:.0f} s)", end="" if done < n else "\n",
                  file=sys.stderr, flush=True)
