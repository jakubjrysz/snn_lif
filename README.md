# Temat 17 — Sieć impulsowa (SNN): warstwa neuronów LIF w MyHDL

**Autor:** Jakub Rysz · przedmiot ESL, temat 17 · AGH, grudzień 2026

Warstwa neuronów LIF (leaky integrate-and-fire) sterowana zdarzeniami. Impuls wejściowy
dodaje wiersz wag do potencjałów, więc nie ma żadnych mnożeń. Na niej zbudowana jest cała
sieć 784 → 128 → 10 dla MNIST zakodowanego impulsami. Projekt jest napisany w MyHDL,
sprawdzony bit w bit z modelem w Pythonie i konwertowany do Verilog/VHDL.

## Struktura

```
snn/
  ref_model.py     model referencyjny int (bit w bit jak sprzęt), kodowanie impulsami, ocena
  lif_layer.py     warstwa LIF w MyHDL (P torów, tryb gęsty/zdarzeniowy, upływ shift/mul)
                   + analityczny model taktów
  snn_net.py       cała sieć: bufor wejścia + 2 warstwy + liczniki impulsów wyjść
  cycles.py        model taktów całej sieci
scripts/
  train_snn.py     trening w snnTorch + kwantyzacja do int8 -> weights/snn_q.npz
  convert_hdl.py   MyHDL -> Verilog / VHDL (hdl_out/)
  sweep.py         cykl ulepszania: warianty, P, liczba kroków T -> wyniki/sweep.md
  plot_events.py   takty a liczba impulsów -> wyniki/takty_vs_impulsy.png/.csv
  synth_report.py  zasoby (DSP/BRAM/FF) przez yosys synth_xilinx -> wyniki/synth.md
  demo.py          pokaz na jednym obrazie: cyfra, impulsy krok po kroku, takty wariantów
  verilog_sim.py   symulacja wygenerowanego Veriloga (iverilog) vs model, bit w bit
tests/
  test_layer.py    losowe przypadki (7 konfiguracji, nasycenie, port wag) vs model, takty
  test_net.py      cała sieć na obrazach MNIST vs model (impulsy w każdym kroku, liczniki)
  test_ref_batch.py  model wsadowy (szybki, używany w sweep/plot) = model obraz po obrazie
data/mnist10k.npz  10 000 obrazów MNIST (zapasowy zbiór, gdy brak torchvision)
weights/           wytrenowane wagi (int8 + float)
hdl_out/           wygenerowany Verilog (warstwa 1 i cała sieć, wagi w initial)
wyniki/            tabele, wykres, log symulacji
```

## Uruchomienie

```bash
pip install -r requirements.txt

python scripts/train_snn.py --data torchvision   # pełny MNIST (60k/10k), 2 epoki, kilka minut na CPU
python -m pytest tests/test_layer.py -q      # warstwa vs model, bit w bit + takty
python tests/test_net.py --n 20 --start 0    # cała sieć na 20 obrazach (~12 s/obraz)
python tests/test_net.py --n 3 --event 0 --leak mul --T 3 --P1 4 --P2 5   # inny wariant
python scripts/sweep.py                      # tabele wariantów na całym zbiorze testowym (~30 s)
python scripts/plot_events.py
python scripts/convert_hdl.py                # Verilog do Vivado (--hdl VHDL dla VHDL)
python scripts/synth_report.py               # opcjonalnie, szacunek zasobów bez Vivado
python scripts/verilog_sim.py --n 100        # Verilog w iverilog vs model (wymaga iverilog)
```

> **Wagi.** `weights/` zawiera wagi wytrenowane na pełnym MNIST (60 tys. obrazów, 2 epoki):
> model float 95,69%, progi TH1 = 274, TH2 = 229. Ponowne `train_snn.py` je nadpisze.
>
> **Zbiór testowy.** `sweep.py`, `plot_events.py`, `test_net.py` i końcowa ocena w
> `train_snn.py` używają pełnego zbioru testowego MNIST (10 000 obrazów) z torchvision
> (`data/MNIST/raw`; pliki czyta bezpośrednio, torchvision potrzebny jest tylko do pobrania). Tylko gdy ich go nie ma, wracają do `data/mnist10k.npz` [8000:]
> (2000 obrazów). Wybór wymusza `--data torchvision|npz`, a zakres `--start` i `--n`
> (`--n 0` = wszystkie). Ziarno kodowania obrazu k wynosi 1 000 000 + k we wszystkich
> skryptach, więc symulacja sprzętu i tabele dotyczą tych samych impulsów.

## Pokaz (`scripts/demo.py`)

```bash
python scripts/demo.py --nr 1          # albo --cyfra 7
```

Pokazuje jeden obraz przepuszczony przez symulację sprzętu (ok. 10 s): cyfrę w terminalu,
ile pikseli i neuronów ukrytych było aktywnych w każdym kroku, impulsy 10 wyjść krok po
kroku (`|` = strzał), rozpoznaną cyfrę, zgodność sprzęt = model i takty dla wariantów:

```
   V0 bazowy: gęsto, 1 neuron naraz              2 545 950  ( 25.46 ms)    1.0x
   V1 + pomijanie wejść bez impulsu                385 683  (  3.86 ms)    6.6x
   V3 + 8 neuronów naraz (P1=8, P2=10)              49 507  (  0.50 ms)   51.4x
   zmierzone w symulacji (zdarzeniowo, P1=8): 49 507 taktów
```

Opcje `--P1`, `--P2`, `--event 0/1` i `--leak shift/mul` zmieniają konfigurację sprzętu.

## Model neuronu (zgodny z snnTorch)

`snntorch.Leaky(beta, threshold=1, reset_mechanism="subtract")`, bez biasu:

    mem_t = beta·mem_{t-1} − spk_{t-1}·thr + W·x_t ,   spk_t = [mem_t > thr]

Wersja całkowitoliczbowa w sprzęcie (wagi int8, potencjał int16 z nasyceniem):

* **ACC**: dla każdego impulsu wejściowego `i`: `v[j] = sat(v[j] + W[i,j])` (bez mnożeń)
* **FIRE**: `spk[j] = v[j] > TH`;  `v[j] = sat(leak(v[j]) − spk[j]·TH)`
* `leak`: `v − (v >>> k)` (beta = 1 − 2⁻ᵏ, tu k = 3, beta = 0,875) albo `(v·BETA_Q) >>> 8`

Kwantyzacja per warstwa: `S = 127 / max|W|`, `W_q = round(W·S)`, `TH = round(S·thr)`
(wyszło TH1 = 274, TH2 = 229). Kodowanie wejścia częstotliwościowe na hoście:
`spike = r < piksel`, gdzie `r ~ U{0..255}` (deterministyczne ziarno, więc testy są powtarzalne).
Klasa to argmax liczników impulsów wyjść (przy remisie najniższy indeks).

## Architektura warstwy (`lif_layer`)

```
           in_raddr ─► [bufor impulsów, słowa IW=32 b] ─► in_rdata
                                                     │
 start ─► KONTROLER (FSM: FETCH/WAIT/SCAN/FIRE/DRAIN)│
          koder priorytetowy: najniższy bit słowa ◄──┘   (tryb zdarzeniowy: zera pomijane)
          adres wag = (i·G + g), adres potencjału = g
                │  s0 (rejestr)
   ┌────────────┼──────────────┬─────────────┐
   ▼            ▼              ▼             ▼
 tor 0        tor 1   ...    tor P−1        każdy tor: bank wag N_IN·G × int8 (BRAM)
 s1: odczyt W i v (z przekazaniem)                     bank potencjałów G × int16
 s2: v+w z nasyceniem | leak, próg, reset ─► zapis v, impuls
   └────────────┴──────────────┴─────────────┘
                ▼
        out_spk[g·P + b]  (N_OUT bitów)  ──► done
```

* Neuron `j = g·P + b` siedzi w torze `b` pod adresem `g` (G = N_OUT / P).
* **Wariant gęsty (V0)** przechodzi wszystkie N_IN wejść × G grup, niezależnie od impulsów.
* **Wariant zdarzeniowy** czyta słowo 32 bitów; koder priorytetowy wskazuje najniższy
  ustawiony bit, a `cur & (cur−1)` go kasuje. Puste słowo kosztuje 1 takt.
* Gdy G = 1, dwie kolejne operacje trafiają w ten sam neuron. Obsługuje to przekazanie
  (forwarding) wyniku z s2 do s1, co sprawdza konfiguracja testowa (40, 12, P=12).
* Port `w_we/w_lane/w_addr/w_data` służy do ładowania wag przez DMA. W symulacji i w
  Verilogu wagi mogą też być wartościami początkowymi BRAM.

Takty jednego kroku (od `start` do odczytu `done`), zgodne z symulacją co do taktu:

    gęsto:        2 + Σ_słowa (2 + bity·G) + G + 2
    zdarzeniowo:  2 + Σ_słowa (2 + max(1, impulsy·G)) + G + 2
    sieć:         L1 + L2 + 2

## Weryfikacja

| Test | Wynik |
|---|---|
| `test_layer.py`: 7 konfiguracji (P = 1…12, IW = 8/16/32, niepełne słowo, shift/mul, gęsto/zdarzeniowo), 2 obrazy × 12 kroków | impulsy bit w bit = model; takty = model analityczny |
| nasycenie (v_bits = 12, duże dodatnie wagi), ładowanie wag portem | zgodne |
| `test_net.py`: 30 obrazów MNIST test, wagi z pełnego MNIST, P1 = 8, zdarzeniowo, T = 25 | **30/30 bit w bit** (impulsy wyjść w każdym kroku + liczniki) i takty = model; dokładność 29/30 = model int |
| `test_net.py`: gęsto + mul, P1 = 4, P2 = 5 | zgodne, takty = model |
| `verilog_sim.py`: wygenerowany Verilog całej sieci w iverilog, 100 obrazów MNIST test | **100/100 bit w bit**, takty = model 100/100, dokładność 99/100 |
| `verilog_sim.py --P1 4 --event 0 --leak mul`: wariant gęsty z mnożeniem, 2 obrazy | 2/2 bit w bit, takty = model |
| konwersja do Verilog i VHDL (wszystkie warianty) | OK; Verilog syntezuje się w yosys (xc7) |

## Wyniki (cykl ulepszania, L06)

Pełny zbiór testowy MNIST (10 000 obrazów), wagi z pełnego MNIST. Dokładność policzona modelem
int (bit w bit jak sprzęt), takty z modelu zweryfikowanego symulacją MyHDL i Veriloga. Czas przy
założonych 100 MHz (do potwierdzenia timingiem w Vivado). Dokładność float po treningu: 95,69%.

| Wariant | T | Dokładność | Takty/obraz (śr.) | Takty max | µs/obraz | Dodawania/obraz |
|---|---|---|---|---|---|---|
| V0 punkt odniesienia: gęsto, P=1, upływ z mnożeniem | 25 | 95,73% | 2 545 950 | 2 545 950 | 25 460 | 2 540 800 |
| V1 + zdarzeniowo (tylko aktywne wejścia) | 25 | 95,73% | 347 883 | 833 254 | 3 479 | 342 544 |
| V2 + upływ jako przesunięcie (0 DSP) | 25 | 95,70% | 347 903 | 833 274 | 3 479 | 342 564 |
| V3 + 8 neuronów równolegle (P1=8, P2=10) | 25 | 95,70% | 44 850 | 105 509 | 448 | 342 564 |
| V4 + mniej kroków czasu (T=15) | 15 | 95,69% | 26 903 | 63 181 | 269 | 205 475 |
| V5 + mniej kroków czasu (T=10) | 10 | 95,63% | 17 933 | 42 102 | 179 | 136 957 |

* Kwantyzacja do int8 nie kosztuje dokładności: 95,70% wobec 95,69% modelu float.
* Średnio aktywnych jest 103 z 784 wejść na krok (13,2%) i 45,7 ze 128 neuronów ukrytych,
  dlatego tryb zdarzeniowy daje 7,3× mniej taktów bez zmiany wyniku. Razem V0 → V3: 57×.
* W trybie zdarzeniowym koszt rośnie liniowo z liczbą impulsów: przy P1 = 8 wychodzi
  ≈ 16,1 taktu na impuls wejściowy + 3 244 (`wyniki/takty_vs_impulsy.png`). W trybie gęstym
  koszt jest stały (318 925 przy P1 = 8).
* Wzrost P1 skaluje się prawie liniowo do ~16. Dalej dominuje stała część: odczyt słów
  (2 takty × 25 słów × T) i warstwa 2 (prawo Amdahla). P1 = 128 daje tylko 59,5×.
* Dokładność a T: T = 1 → 91,7%, T = 2 → 94,8%, T = 5 → 95,6%, T = 25 → 95,7%.
  Szczegóły w `wyniki/sweep.md`.
* Dla porównania wersja bazowa bez uczenia (`snn_lif_base`, jedna warstwa, wagi z uśrednionych
  obrazów cyfr) osiąga 78,8%.

### Zasoby warstwy 1 (784 → 128), yosys `synth_xilinx` (xc7, przed mapowaniem LUT)

| Wariant | DSP48E1 | BRAM36 | FF | LUTRAM |
|---|---|---|---|---|
| P1, gęsto, mul | 1 | 25 | 234 | 12 |
| P1, zdarzeniowo, mul | 1 | 25 | 228 | 12 |
| P1, zdarzeniowo, shift | **0** | 25 | 228 | 12 |
| P8, zdarzeniowo, shift | **0** | 28 | 211 | 24 |
| P8, zdarzeniowo, mul | 8 | 28 | 211 | 24 |
| P32, zdarzeniowo, shift | 0 | 32 | 198 | 96 |

Wagi to 784·128 B ≈ 100 KB ≈ 22 BRAM36 (Z-7020 ma 140). Upływ przez przesunięcie
usuwa wszystkie DSP. LUT-y i timing trzeba wziąć z Vivado: yosys w tym środowisku
nie mapował do LUT, a w `wyniki/synth.md` jest tylko liczba bramek generycznych.

## Porównanie liczby epok

`python scripts/train_snn.py --epochs 5 --eval-each --out-dir wyniki/epoki` zapisuje wagi po każdej
epoce i mierzy dokładność (pełny MNIST test, model int8 = sprzęt):

| Epoki | Float | int8 |
|---|---|---|
| 1 | 94,57% | 94,63% |
| 2 | 95,50% | 95,43% |
| 3 | 96,06% | 96,10% |
| 4 | 96,62% | 96,66% |
| 5 | 96,51% | 96,56% |

Liczba taktów się nie zmienia (ta sama aktywność sieci). Różnice między treningami to ok. 0,3 pkt.

## Prezentacja

`prezentacja/SNN_LIF_prezentacja.pptx`: 13 slajdów w szablonie AGH, z notatkami prelegenta:
schemat rozpoznawania krok po kroku, pliki Veriloga i porty układu oraz wykresy (cykl
ulepszania, takty a liczba impulsów, równoległość P1, dokładność a T, porównanie liczby epok).

## Możliwe dalsze kroki

1. Vivado: synteza `hdl_out/*.v` (LUT, timing, f_max).
2. Prototyp, np. PYNQ-Z2: kodowanie impulsami na ARM, transfer słów przez DMA/AXI, odczyt liczników.
3. Dalsze ulepszenia: potokowanie warstw (L2 liczy krok t, a L1 już t+1), prefetch słowa
   wejściowego (−2 takty/słowo), koder impulsów LFSR w układzie, wagi int4.
