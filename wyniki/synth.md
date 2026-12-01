# Zasoby warstwy 1 (784 → 128), yosys synth_xilinx (xc7)

Z-7020: 220 DSP48E1, 140 RAMB36 (= 280 RAMB18), 106 400 FF, 53 200 LUT.

| Wariant | DSP48E1 | BRAM36 (równoważnie) | FF | LUTRAM (RAM32M/64M) | CARRY4 | bramki przed mapowaniem LUT |
|---|---|---|---|---|---|---|
| P1_dense_mul | 1 | 25 | 234 | 12 | 33 | 4042 |
| P1_ev_mul | 1 | 25 | 228 | 12 | 37 | 4564 |
| P1_ev_shift | 0 | 25 | 228 | 12 | 42 | 4628 |
| P8_ev_shift | 0 | 28 | 211 | 24 | 222 | 23666 |
| P8_ev_mul | 8 | 28 | 211 | 24 | 182 | 23154 |
| P32_ev_shift | 0 | 32 | 198 | 96 | 869 | 93992 |
