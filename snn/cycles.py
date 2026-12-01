"""Model taktów całej sieci (zweryfikowany symulacją w tests/test_net.py)."""
from math import ceil

import numpy as np

from .lif_layer import layer_cycles

NET_OVERHEAD = 2      # start -> st1, d1 -> st2, d2 -> done


def words(bits, IW):
    NW = ceil(len(bits) / IW)
    return [int(np.sum(bits[w * IW:(w + 1) * IW])) for w in range(NW)]


def net_step_cycles(s_in, s_hid, n_hid, n_out, P1, P2, IW, event):
    c1 = layer_cycles(len(s_in), n_hid, P1, IW, event, words(s_in, IW))
    c2 = layer_cycles(n_hid, n_out, P2, IW, event, words(s_hid, IW))
    return c1 + c2 + NET_OVERHEAD


def net_image_cycles(spikes_in, log, n_hid, n_out, P1, P2, IW, event):
    return sum(net_step_cycles(spikes_in[t], log["spk_hid"][t], n_hid, n_out, P1, P2, IW, event)
               for t in range(spikes_in.shape[0]))


def word_counts(S, IW):
    """S bool [..., n] -> liczba impulsów w każdym słowie [..., NW]."""
    n = S.shape[-1]
    NW = ceil(n / IW)
    pad = NW * IW - n
    if pad:
        S = np.concatenate([S, np.zeros(S.shape[:-1] + (pad,), bool)], axis=-1)
    return S.reshape(S.shape[:-1] + (NW, IW)).sum(-1)


def layer_cycles_arr(n_in, n_out, P, IW, event, wc):
    """Wektorowa wersja lif_layer.layer_cycles; wc [..., NW] -> takty [...]."""
    G = n_out // P
    NW = ceil(n_in / IW)
    if event:
        per = 2 + np.where(wc > 0, wc * G, 1)
        return 2 + per.sum(-1) + G + 2
    return np.full(wc.shape[:-1], 2 + 2 * NW + n_in * G + G + 2)


def net_cycles_arr(wc_in, wc_hid, n_in, n_hid, n_out, P1, P2, IW, event):
    """wc_in [B, T, NW1], wc_hid [B, T, NW2] -> takty na obraz [B]."""
    c = (layer_cycles_arr(n_in, n_hid, P1, IW, event, wc_in)
         + layer_cycles_arr(n_hid, n_out, P2, IW, event, wc_hid) + NET_OVERHEAD)
    return c.sum(-1)
