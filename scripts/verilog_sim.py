"""Symulacja wygenerowanego Veriloga (iverilog) na obrazach MNIST i porównanie z modelem.

Sprawdza ostatni element łańcucha: model Python = MyHDL = Verilog, który trafia do Vivado.

  1. bierze hdl_out/snn_net_<konfig>.v (albo generuje go przez convert_hdl.py),
  2. zapisuje impulsy wejściowe obrazów do pliku (słowa 32-bitowe, hex),
  3. generuje testbench w Verilogu (zapis bufora, start, czekanie na done, odczyt liczników),
  4. uruchamia iverilog + vvp i porównuje impulsy wyjść w każdym kroku, liczniki i takty.

    sudo apt install iverilog        (Windows: https://bleyer.org/icarus/)
    python scripts/verilog_sim.py --n 100
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from snn.ref_model import NetQ, encode_rate, run_net  # noqa: E402
from snn.cycles import net_image_cycles  # noqa: E402
from snn.data import load_test  # noqa: E402
from tests.test_layer import pack_words  # noqa: E402

SEED0 = 1_000_000

TB = """`timescale 1ns/1ps
module tb;
  reg clk = 0, rst = 1, start = 0, clear = 0, in_we = 0;
  reg [4:0] in_waddr = 0;
  reg [31:0] in_wdata = 0;
  reg [3:0] cnt_sel = 0;
  wire busy, done;
  wire [9:0] out_spk;
  wire [7:0] cnt_out;
  reg [31:0] stim [0:{NWORDS}];
  integer im, t, w, j, f, n, base;
  {TOP} dut(.clk(clk), .rst(rst), .start(start), .clear(clear), .busy(busy), .done(done),
            .in_we(in_we), .in_waddr(in_waddr), .in_wdata(in_wdata), .out_spk(out_spk),
            .cnt_sel(cnt_sel), .cnt_out(cnt_out));
  always #5 clk = ~clk;
  initial begin
    $readmemh("{STIM}", stim);
    f = $fopen("{OUT}", "w");
    repeat (2) @(posedge clk);
    rst <= 0;
    for (im = 0; im < {N}; im = im + 1) begin
      @(posedge clk) clear <= 1;
      @(posedge clk) clear <= 0;
      while (!done) @(posedge clk);
      for (t = 0; t < {T}; t = t + 1) begin
        base = (im * {T} + t) * {NW};
        for (w = 0; w < {NW}; w = w + 1) begin
          @(posedge clk);
          in_we <= 1; in_waddr <= w; in_wdata <= stim[base + w];
        end
        @(posedge clk) begin in_we <= 0; start <= 1; end
        @(posedge clk) start <= 0;
        n = 1;
        while (!done) begin @(posedge clk); n = n + 1; end
        $fwrite(f, "S %0d %0d %0d\\n", im, out_spk, n);
      end
      @(posedge clk);
      for (j = 0; j < 10; j = j + 1) begin
        cnt_sel <= j; #1;
        $fwrite(f, "C %0d %0d %0d\\n", im, j, cnt_out);
      end
    end
    $fclose(f);
    $finish;
  end
endmodule
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--P1", type=int, default=8)
    ap.add_argument("--event", type=int, default=1)
    ap.add_argument("--leak", default="shift", choices=["shift", "mul"])
    ap.add_argument("--data", default="auto", choices=["auto", "torchvision", "npz"])
    a = ap.parse_args()
    if not shutil.which("iverilog"):
        sys.exit("brak iverilog w PATH (sudo apt install iverilog / https://bleyer.org/icarus/)")

    net = NetQ.load(os.path.join(ROOT, "weights", "snn_q.npz"), leak_mode=a.leak)
    T, IW = int(net.meta["steps"]), 32
    NW = (net.cfg1.n_in + IW - 1) // IW
    X, Y, dname = load_test(a.data)
    X, Y = X[a.start:a.start + a.n], Y[a.start:a.start + a.n]
    n = len(X)

    out = os.path.join(ROOT, "hdl_out")
    top = f"snn_net_P{a.P1}_{'ev' if a.event else 'dense'}_{a.leak}"
    vfile = os.path.join(out, top + ".v")
    if not os.path.exists(vfile):
        print("generuję", vfile)
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "convert_hdl.py"),
                        "--what", "net", "--P1", str(a.P1), "--event", str(a.event),
                        "--leak", a.leak], check=True, capture_output=True)

    work = os.path.join(out, "vsim")
    os.makedirs(work, exist_ok=True)
    spikes = [encode_rate(X[k], T, SEED0 + a.start + k) for k in range(n)]
    with open(os.path.join(work, "stim.hex"), "w") as f:
        for sp in spikes:
            for t in range(T):
                for wv in pack_words(sp[t], IW):
                    f.write(f"{wv:08x}\n")
    tb = TB.format(NWORDS=n * T * NW, TOP=top, STIM="stim.hex", OUT="out.txt",
                   N=n, T=T, NW=NW)
    with open(os.path.join(work, "tb.v"), "w") as f:
        f.write(tb)

    t0 = time.time()
    subprocess.run(["iverilog", "-g2005", "-o", "sim.vvp", "tb.v", vfile], cwd=work, check=True)
    subprocess.run(["vvp", "-n", "sim.vvp"], cwd=work, check=True, capture_output=True)
    dt = time.time() - t0

    spk = [[] for _ in range(n)]
    cyc = [0] * n
    cnt = [[0] * 10 for _ in range(n)]
    for line in open(os.path.join(work, "out.txt")):
        p = line.split()
        if p[0] == "S":
            im, v, c = int(p[1]), int(p[2]), int(p[3])
            spk[im].append([(v >> j) & 1 for j in range(10)])
            cyc[im] += c
        else:
            cnt[int(p[1])][int(p[2])] = int(p[3])

    ok_bits = ok_cyc = ok_cls = 0
    for k in range(n):
        c, log = run_net(net, spikes[k])
        same = (np.array_equal(np.array(log["spk_out"], dtype=int), np.array(spk[k]))
                and list(np.minimum(c, 255)) == cnt[k])
        ok_bits += same
        ok_cyc += cyc[k] == net_image_cycles(spikes[k], log, net.cfg1.n_out, net.cfg2.n_out,
                                             a.P1, 10, IW, bool(a.event))
        ok_cls += int(np.argmax(cnt[k])) == Y[k]
        if not same:
            print(f"obraz {k}: NIEZGODNOŚĆ model {c.tolist()} verilog {cnt[k]}")
    print(f"zbiór: {dname}, obrazy {a.start}..{a.start + n - 1}, Verilog: {os.path.basename(vfile)}")
    print(f"Verilog = model bit w bit: {ok_bits}/{n}; takty = model taktów: {ok_cyc}/{n}")
    print(f"dokładność Veriloga: {ok_cls}/{n}; średnio {np.mean(cyc):.0f} taktów/obraz")
    print(f"czas symulacji iverilog: {dt:.0f} s")
    assert ok_bits == n and ok_cyc == n


if __name__ == "__main__":
    main()
