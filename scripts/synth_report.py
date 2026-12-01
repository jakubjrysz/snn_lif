"""Szacunek zasobów warstwy 1 (784x128) dla Zynq-7000 (xc7) przez yosys synth_xilinx.

Liczy DSP48E1, BRAM (RAMB18/36), przerzutniki i LUTRAM do etapu przed mapowaniem LUT
(dokładne LUT-y daje Vivado: wygenerowany Verilog z scripts/convert_hdl.py).

    pip install yowasp-yosys
    python scripts/synth_report.py                 -> wyniki/synth.md
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = [  # P1, event, leak
    (1, 0, "mul"),
    (1, 1, "mul"),
    (1, 1, "shift"),
    (8, 1, "shift"),
    (8, 1, "mul"),
    (32, 1, "shift"),
]
KEYS = ["DSP48E1", "RAMB36E1", "RAMB18E1", "FDRE", "FDSE", "CARRY4",
        "RAM32M", "RAM64M", "RAM128X1D", "RAM256X1S", "RAM64X1D", "RAM32X1D"]


def run(P1, ev, leak, outdir):
    tag = f"P{P1}_{'ev' if ev else 'dense'}_{leak}_noinit"
    top = f"lif_layer1_{tag}"
    v = os.path.join(outdir, top + ".v")
    if not os.path.exists(v):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "convert_hdl.py"),
                        "--P1", str(P1), "--event", str(ev), "--leak", leak, "--what", "layer", "--no-init",
                        "--out", outdir], check=True, capture_output=True)
    stat = os.path.join(outdir, top + ".stat")
    cmd = (f"read_verilog {v}; synth_xilinx -family xc7 -top {top} -flatten -run :map_luts; "
           f"tee -q -o {stat} stat")
    yosys = os.environ.get("YOSYS", "yowasp-yosys")
    subprocess.run([yosys, "-q", "-p", cmd], check=True, capture_output=True)
    txt = open(stat).read()
    res = {}
    for k in KEYS:
        m = re.search(r"^\s+(\d+)\s+" + k + r"\s*$", txt, re.M)
        res[k] = int(m.group(1)) if m else 0
    gates = sum(int(m.group(1)) for m in re.finditer(r"^\s+(\d+)\s+\$_\w+_\s*$", txt, re.M))
    res["gates"] = gates
    return tag, res


def main():
    outdir = os.path.join(ROOT, "hdl_out", "synth")
    os.makedirs(outdir, exist_ok=True)
    rows = ["# Zasoby warstwy 1 (784 → 128), yosys synth_xilinx (xc7)\n",
            "Z-7020: 220 DSP48E1, 140 RAMB36 (= 280 RAMB18), 106 400 FF, 53 200 LUT.\n",
            "| Wariant | DSP48E1 | BRAM36 (równoważnie) | FF | LUTRAM (RAM32M/64M) | CARRY4 | bramki przed mapowaniem LUT |",
            "|---|---|---|---|---|---|---|"]
    for P1, ev, leak in CONFIGS:
        tag, r = run(P1, ev, leak, outdir)
        bram = r["RAMB36E1"] + r["RAMB18E1"] / 2
        lutram = r["RAM32M"] + r["RAM64M"] + r["RAM128X1D"] + r["RAM256X1S"] + r["RAM64X1D"] + r["RAM32X1D"]
        line = (f"| {tag} | {r['DSP48E1']} | {bram:g} | {r['FDRE'] + r['FDSE']} | {lutram} | "
                f"{r['CARRY4']} | {r['gates']} |")
        print(line, flush=True)
        line = line.replace("_noinit", "")
        rows.append(line)
    os.makedirs(os.path.join(ROOT, "wyniki"), exist_ok=True)
    with open(os.path.join(ROOT, "wyniki", "synth.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
