"""Warstwa neuronów LIF (leaky integrate-and-fire) w MyHDL.

Architektura
------------
* P torów (lane). Tor b obsługuje neurony j = g*P + b, g = 0..G-1, G = N_OUT / P.
  Każdy tor ma własny bank wag (N_IN*G słów, BRAM) i bank potencjałów (G słów).
* Wejście: wektor impulsów kroku czasu, czytany słowami po IW bitów z pamięci
  zewnętrznej (in_raddr -> in_rdata, odczyt synchroniczny, opóźnienie 1 takt).
* Krok czasu (impuls ``start``):
    ACC  : dla każdego aktywnego wejścia i: v[j] += W[i, j]  (bez mnożeń, z nasyceniem)
           EVENT=False (wariant 0): przechodzi wszystkie N_IN wejść, zera też kosztują takty
           EVENT=True  (ulepszenie): koder priorytetowy przeskakuje zera w słowie
    FIRE : spk[j] = v[j] > TH ;  v[j] = sat(leak(v[j]) - spk[j]*TH)
  potem ``done`` (1 takt) i wynik w ``out_spk`` (N_OUT bitów).
* ``clear``: zeruje potencjały i out_spk (początek nowego obrazu).
* leak: "shift" -> v - (v >>> K)  (bez DSP);  "mul" -> (v*BETA_Q) >>> QBITS (1 DSP na tor).
* Potok toru: s0 (adresy z kontrolera) -> s1 (odczyt BRAM) -> s2 (obliczenie i zapis),
  z przekazaniem (forwarding) wyniku, gdy dwie kolejne operacje trafiają w ten sam neuron.
* Port zapisu wag (w_we, w_lane, w_addr, w_data) do ładowania przez DMA; w symulacji
  wagi mogą być też podane jako wartości początkowe pamięci (w_init).
"""
from math import ceil

from myhdl import (block, always, always_seq, always_comb, Signal, intbv, enum,
                   ConcatSignal, instances, downrange)

OP_ACC, OP_FIRE, OP_CLR = 0, 1, 2


def _bits(n):
    return max(1, (n - 1).bit_length())


@block
def lif_lane(clk, rst, s0_valid, s0_op, s0_waddr, s0_vaddr, spk_o,
             w_we, w_lane, w_addr, w_data,
             LANE, G, DEPTH_W, TH, LEAK_MODE, LEAK_K, BETA_Q, QBITS, W_BITS, V_BITS, w_init):
    wmin, wmax = -(1 << (W_BITS - 1)), 1 << (W_BITS - 1)
    vmin, vmax = -(1 << (V_BITS - 1)), 1 << (V_BITS - 1)
    VLO, VHI = vmin, vmax - 1

    if w_init is None:
        w_init = [0] * DEPTH_W
    wmem = [Signal(intbv(int(x), min=wmin, max=wmax)) for x in w_init]
    vmem = [Signal(intbv(0, min=vmin, max=vmax)) for _ in range(G)]

    w_q = Signal(intbv(0, min=wmin, max=wmax))
    v_q = Signal(intbv(0, min=vmin, max=vmax))
    v_new = Signal(intbv(0, min=vmin, max=vmax))
    valid1 = Signal(bool(0))
    op1 = Signal(intbv(0)[2:])
    vaddr1 = Signal(intbv(0, min=0, max=max(G, 2)))

    # --- pamięć wag (BRAM): zapis z hosta, odczyt synchroniczny
    @always(clk.posedge)
    def wmem_proc():
        if w_we and w_lane == LANE:
            wmem[w_addr].next = w_data
        w_q.next = wmem[s0_waddr]

    # --- potencjały: odczyt z przekazaniem + zapis w s2
    @always(clk.posedge)
    def vmem_proc():
        if valid1 and s0_vaddr == vaddr1:
            v_q.next = v_new
        else:
            v_q.next = vmem[s0_vaddr]
        if valid1:
            vmem[vaddr1].next = v_new

    @always_seq(clk.posedge, reset=rst)
    def pipe():
        valid1.next = s0_valid
        op1.next = s0_op
        vaddr1.next = s0_vaddr

    # --- s2: obliczenie nowego potencjału
    if LEAK_MODE == "shift":
        @always_comb
        def calc():
            s = intbv(0, min=4 * vmin, max=4 * vmax)
            if op1 == OP_ACC:
                s[:] = v_q + w_q
            elif op1 == OP_FIRE:
                s[:] = v_q - (v_q >> LEAK_K)
                if v_q > TH:
                    s[:] = s - TH
            else:
                s[:] = 0
            if s > VHI:
                v_new.next = VHI
            elif s < VLO:
                v_new.next = VLO
            else:
                v_new.next = s
            spk_o.next = valid1 and op1 == OP_FIRE and v_q > TH
    elif LEAK_MODE == "mul":
        @always_comb
        def calc():
            s = intbv(0, min=4 * vmin, max=4 * vmax)
            m = intbv(0, min=vmin * (1 << QBITS), max=vmax * (1 << QBITS))
            if op1 == OP_ACC:
                s[:] = v_q + w_q
            elif op1 == OP_FIRE:
                m[:] = v_q * BETA_Q
                s[:] = m >> QBITS
                if v_q > TH:
                    s[:] = s - TH
            else:
                s[:] = 0
            if s > VHI:
                v_new.next = VHI
            elif s < VLO:
                v_new.next = VLO
            else:
                v_new.next = s
            spk_o.next = valid1 and op1 == OP_FIRE and v_q > TH
    else:
        raise ValueError(LEAK_MODE)

    return instances()


@block
def lif_layer(clk, rst, start, clear, busy, done, in_raddr, in_rdata, out_spk,
              w_we, w_lane, w_addr, w_data,
              N_IN, N_OUT, P=1, IW=32, TH=256, LEAK_MODE="shift", LEAK_K=3, BETA_Q=224,
              QBITS=8, W_BITS=8, V_BITS=16, EVENT=True, w_init=None):
    assert N_OUT % P == 0, "N_OUT musi być podzielne przez P"
    G = N_OUT // P
    NW = ceil(N_IN / IW)
    LAST_NB = N_IN - (NW - 1) * IW               # liczba ważnych bitów w ostatnim słowie
    LAST_MASK = (1 << LAST_NB) - 1
    DEPTH_W = N_IN * G

    # ------------------------------------------------------------ tory
    s0_valid = Signal(bool(0))
    s0_op = Signal(intbv(0)[2:])
    s0_waddr = Signal(intbv(0, min=0, max=max(DEPTH_W, 2)))
    s0_vaddr = Signal(intbv(0, min=0, max=max(G, 2)))
    spk = [Signal(bool(0)) for _ in range(P)]

    lanes = []
    for b in range(P):
        init = None
        if w_init is not None:
            # słowo toru b pod adresem i*G + g = W[i, g*P + b]
            init = [int(w_init[i][g * P + b]) for i in range(N_IN) for g in range(G)]
        lanes.append(lif_lane(clk, rst, s0_valid, s0_op, s0_waddr, s0_vaddr, spk[b],
                              w_we, w_lane, w_addr, w_data,
                              LANE=b, G=G, DEPTH_W=DEPTH_W, TH=TH, LEAK_MODE=LEAK_MODE,
                              LEAK_K=LEAK_K, BETA_Q=BETA_Q, QBITS=QBITS, W_BITS=W_BITS,
                              V_BITS=V_BITS, w_init=init))

    if P > 1:
        spkvec = ConcatSignal(*reversed(spk))
    else:
        spkvec = Signal(intbv(0)[1:])

        @always_comb
        def spk1():
            spkvec.next = spk[0]

    # ------------------------------------------------------------ kontroler
    St = enum("IDLE", "CLR", "FETCH", "WAIT", "SCAN", "FIRE", "DRAIN")
    state = Signal(St.IDLE)
    wi = Signal(intbv(0, min=0, max=NW + 1))
    cur = Signal(intbv(0)[IW:])
    bi = Signal(intbv(0, min=0, max=IW + 1))
    g = Signal(intbv(0, min=0, max=G + 1))
    dcnt = Signal(bool(0))
    pidx = Signal(intbv(0, min=0, max=IW))
    cur_rest = Signal(intbv(0)[IW:])
    # kopia s1 w kontrolerze (do zapisu impulsów wyjściowych)
    fire1 = Signal(bool(0))
    g1 = Signal(intbv(0, min=0, max=max(G, 2)))

    @always_comb
    def penc():
        # koder priorytetowy: indeks najniższego ustawionego bitu
        t = intbv(0, min=0, max=IW)
        for k in downrange(IW):
            if cur[k]:
                t[:] = k
        pidx.next = t
        cur_rest.next = cur & (cur - 1)          # cur bez najniższego bitu

    @always_comb
    def outs():
        in_raddr.next = wi if wi < NW else 0
        busy.next = state != St.IDLE

    @always_seq(clk.posedge, reset=rst)
    def ctrl():
        done.next = 0
        s0_valid.next = 0
        fire1.next = s0_valid and s0_op == OP_FIRE
        g1.next = s0_vaddr
        # zapis impulsów z s2
        if fire1:
            for b in range(P):
                out_spk.next[g1 * P + b] = spkvec[b]

        if state == St.IDLE:
            if clear:
                g.next = 0
                state.next = St.CLR
            elif start:
                wi.next = 0
                state.next = St.FETCH

        elif state == St.CLR:
            out_spk.next = 0
            s0_valid.next = 1
            s0_op.next = OP_CLR
            s0_vaddr.next = g
            if g == G - 1:
                dcnt.next = 0
                state.next = St.DRAIN
            else:
                g.next = g + 1

        elif state == St.FETCH:
            state.next = St.WAIT

        elif state == St.WAIT:
            if wi == NW - 1:
                cur.next = in_rdata & LAST_MASK
            else:
                cur.next = in_rdata
            bi.next = 0
            g.next = 0
            state.next = St.SCAN

        elif state == St.SCAN:
            if EVENT:
                if cur == 0:
                    if wi == NW - 1:
                        g.next = 0
                        state.next = St.FIRE
                    else:
                        wi.next = wi + 1
                        state.next = St.FETCH
                else:
                    s0_valid.next = 1
                    s0_op.next = OP_ACC
                    s0_waddr.next = (wi * IW + pidx) * G + g
                    s0_vaddr.next = g
                    if g == G - 1:
                        g.next = 0
                        cur.next = cur_rest
                        if cur_rest == 0:
                            if wi == NW - 1:
                                state.next = St.FIRE
                            else:
                                wi.next = wi + 1
                                state.next = St.FETCH
                    else:
                        g.next = g + 1
            else:
                s0_valid.next = cur[bi]
                s0_op.next = OP_ACC
                s0_waddr.next = (wi * IW + bi) * G + g
                s0_vaddr.next = g
                if g == G - 1:
                    g.next = 0
                    if (wi == NW - 1 and bi == LAST_NB - 1) or bi == IW - 1:
                        if wi == NW - 1:
                            state.next = St.FIRE
                        else:
                            wi.next = wi + 1
                            state.next = St.FETCH
                    else:
                        bi.next = bi + 1
                else:
                    g.next = g + 1

        elif state == St.FIRE:
            s0_valid.next = 1
            s0_op.next = OP_FIRE
            s0_vaddr.next = g
            if g == G - 1:
                dcnt.next = 0
                state.next = St.DRAIN
            else:
                g.next = g + 1

        elif state == St.DRAIN:
            if dcnt:
                done.next = 1
                state.next = St.IDLE
            else:
                dcnt.next = 1

    return instances()


def layer_cycles(n_in, n_out, P, IW, event, n_ev_per_word):
    """Analityczny model taktów jednego kroku (od taktu z ``start`` do taktu z ``done``),
    zweryfikowany symulacją w tests/test_layer.py.
    n_ev_per_word: lista liczby impulsów w kolejnych słowach wejścia."""
    G = n_out // P
    NW = ceil(n_in / IW)
    cyc = 2                                   # start -> FETCH, done -> odczyt
    for w in range(NW):
        cyc += 2                              # FETCH, WAIT
        if event:
            e = n_ev_per_word[w]
            cyc += e * G if e else 1          # puste słowo: 1 takt na sprawdzenie
        else:
            nb = IW if w < NW - 1 else n_in - (NW - 1) * IW
            cyc += nb * G
    cyc += G + 2                              # FIRE + DRAIN
    return cyc


def clear_cycles(n_out, P):
    return 2 + n_out // P + 2
