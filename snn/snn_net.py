"""Cała sieć 784 -> H -> 10 z dwóch warstw ``lif_layer`` (prototyp toru wejście -> decyzja).

* Host zapisuje impulsy wejściowe kroku czasu do bufora (in_we/in_waddr/in_wdata, słowa IW bitów)
  i podaje ``start``. Warstwa 1 liczy krok, potem warstwa 2 czyta impulsy ukryte bezpośrednio
  z rejestru out_spk warstwy 1 (adapter słów), na końcu ``done``.
* Liczniki impulsów 10 wyjść (cnt_sel -> cnt_out) zerowane przez ``clear``; klasa = argmax
  liczników (liczy host, remis -> najniższy indeks).
"""
from math import ceil

from myhdl import block, always, always_seq, always_comb, Signal, intbv, instances

from .lif_layer import lif_layer


@block
def snn_net(clk, rst, start, clear, busy, done,
            in_we, in_waddr, in_wdata, out_spk, cnt_sel, cnt_out,
            W1, W2, TH1, TH2, P1=8, P2=10, IW=32, LEAK_MODE="shift", LEAK_K=3, BETA_Q=224,
            QBITS=8, V_BITS=16, EVENT=True, CNT_BITS=8):
    N_IN, H = len(W1), len(W1[0])
    N_O = len(W2[0])
    NW1 = ceil(N_IN / IW)
    NW2 = ceil(H / IW)

    # bufor wejścia (BRAM)
    inmem = [Signal(intbv(0)[IW:]) for _ in range(NW1)]
    raddr1 = Signal(intbv(0, min=0, max=max(NW1, 2)))
    rdata1 = Signal(intbv(0)[IW:])

    @always(clk.posedge)
    def inram():
        if in_we:
            inmem[in_waddr].next = in_wdata
        rdata1.next = inmem[raddr1]

    # warstwa 1
    st1, d1, b1, clr_any = [Signal(bool(0)) for _ in range(4)]
    spk1 = Signal(intbv(0)[H:])
    z_we = Signal(bool(0))
    z_lane = Signal(intbv(0, min=0, max=2))
    z_addr = Signal(intbv(0, min=0, max=2))
    z_data = Signal(intbv(0, min=-128, max=128))
    L1 = lif_layer(clk, rst, st1, clear, b1, d1, raddr1, rdata1, spk1,
                   z_we, z_lane, z_addr, z_data,
                   N_IN=N_IN, N_OUT=H, P=P1, IW=IW, TH=TH1, LEAK_MODE=LEAK_MODE, LEAK_K=LEAK_K,
                   BETA_Q=BETA_Q, QBITS=QBITS, V_BITS=V_BITS, EVENT=EVENT, w_init=W1)

    # adapter: słowa impulsów ukrytych dla warstwy 2 (odczyt rejestrowany jak z BRAM)
    raddr2 = Signal(intbv(0, min=0, max=max(NW2, 2)))
    rdata2 = Signal(intbv(0)[IW:])

    @always(clk.posedge)
    def hid_words():
        for k in range(IW):
            if raddr2 * IW + k < H:
                rdata2.next[k] = spk1[raddr2 * IW + k]
            else:
                rdata2.next[k] = 0

    # warstwa 2
    st2, d2, b2 = [Signal(bool(0)) for _ in range(3)]
    L2 = lif_layer(clk, rst, st2, clear, b2, d2, raddr2, rdata2, out_spk,
                   z_we, z_lane, z_addr, z_data,
                   N_IN=H, N_OUT=N_O, P=P2, IW=IW, TH=TH2, LEAK_MODE=LEAK_MODE, LEAK_K=LEAK_K,
                   BETA_Q=BETA_Q, QBITS=QBITS, V_BITS=V_BITS, EVENT=EVENT, w_init=W2)

    # sekwencja: start -> L1 -> L2 -> done ; clear -> obie warstwy, done gdy obie skończą
    clearing = Signal(bool(0))
    f1 = Signal(bool(0))
    f2 = Signal(bool(0))
    cnt = [Signal(intbv(0)[CNT_BITS:]) for _ in range(N_O)]
    CMAX = (1 << CNT_BITS) - 1

    @always_seq(clk.posedge, reset=rst)
    def seq():
        st1.next = 0
        st2.next = 0
        done.next = 0
        if clear:
            clearing.next = 1
            f1.next = 0
            f2.next = 0
            for k in range(N_O):
                cnt[k].next = 0
        elif start:
            st1.next = 1
        if clearing:
            if d1:
                f1.next = 1
            if d2:
                f2.next = 1
            if (f1 or d1) and (f2 or d2):
                clearing.next = 0
                done.next = 1
        else:
            if d1:
                st2.next = 1
            if d2:
                done.next = 1
                for k in range(N_O):
                    if out_spk[k] and cnt[k] < CMAX:
                        cnt[k].next = cnt[k] + 1

    @always_comb
    def outs():
        busy.next = b1 or b2 or st1 or st2
        cnt_out.next = cnt[cnt_sel]

    return instances()
