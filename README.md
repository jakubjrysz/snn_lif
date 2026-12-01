# Temat 17 — Sieć impulsowa (SNN): warstwa neuronów LIF w MyHDL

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
```

> **Uwaga o danych.** Wagi w `weights/` wytrenowałem na 8000 obrazach z `data/mnist10k.npz`
> (to, co było dostępne offline) i testowałem na pozostałych 2000. Po uruchomieniu
> `train_snn.py` u siebie dostaniesz trening na pełnym MNIST (60k), a pliki wag się nadpiszą.
> Wtedy puść jeszcze raz testy i `sweep.py`, żeby liczby w raporcie pochodziły z twoich wag.
>
> **Zbiór testowy.** `sweep.py`, `plot_events.py`, `test_net.py` i końcowa ocena w
> `train_snn.py` używają pełnego zbioru testowego MNIST (10 000 obrazów) z torchvision
> (`data/MNIST`). Tylko gdy torchvision go nie ma, wracają do `data/mnist10k.npz` [8000:]
> (2000 obrazów). Wybór wymusza `--data torchvision|npz`, a zakres `--start` i `--n`
> (`--n 0` = wszystkie). Ziarno kodowania obrazu k wynosi 1 000 000 + k we wszystkich
> skryptach, więc symulacja sprzętu i tabele dotyczą tych samych impulsów.

## Model neuronu (zgodny z snnTorch)

`snntorch.Leaky(beta, threshold=1, reset_mechanism="subtract")`, bez biasu:

    mem_t = beta·mem_{t-1} − spk_{t-1}·thr + W·x_t ,   spk_t = [mem_t > thr]

Wersja całkowitoliczbowa w sprzęcie (wagi int8, potencjał int16 z nasyceniem):

* **ACC**: dla każdego impulsu wejściowego `i`: `v[j] = sat(v[j] + W[i,j])` (bez mnożeń)
* **FIRE**: `spk[j] = v[j] > TH`;  `v[j] = sat(leak(v[j]) − spk[j]·TH)`
* `leak`: `v − (v >>> k)` (beta = 1 − 2⁻ᵏ, tu k = 3, beta = 0,875) albo `(v·BETA_Q) >>> 8`

Kwantyzacja per warstwa: `S = 127 / max|W|`, `W_q = round(W·S)`, `TH = round(S·thr)`
(wyszło TH1 = 361, TH2 = 245). Kodowanie wejścia częstotliwościowe na hoście:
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
| `test_net.py`: 40 obrazów MNIST, P1 = 8, zdarzeniowo, T = 25 | **40/40 bit w bit** (impulsy wyjść w każdym kroku + liczniki), dokładność 38/40 = model int |
| `test_net.py`: gęsto + mul, P1 = 4, P2 = 5 | zgodne, takty = model |
| konwersja do Verilog i VHDL (wszystkie warianty) | OK; Verilog syntezuje się w yosys (xc7) |

## Wyniki (cykl ulepszania, L06)

Dokładność policzona modelem int (bit w bit jak sprzęt), 2000 obrazów testowych z zapasowego zbioru, wagi z 8 tys. obrazów. Po treningu na pełnym MNIST uruchom `sweep.py` ponownie: policzy wszystko na 10 000 obrazów testowych. Takty
z modelu zweryfikowanego symulacją. Czas przy założonych 100 MHz (do potwierdzenia
timingiem w Vivado). Dokładność float po treningu: 93,6%.

| Wariant | T | Dokładność | Takty/obraz (śr.) | Takty max | µs/obraz | Dodawania/obraz |
|---|---|---|---|---|---|---|
| V0 punkt odniesienia: gęsto, P=1, upływ z mnożeniem | 25 | 93,45% | 2 545 950 | 2 545 950 | 25 460 | 2 540 800 |
| V1 + zdarzeniowo (tylko aktywne wejścia) | 25 | 93,45% | 345 401 | 740 514 | 3 454 | 340 060 |
| V2 + upływ jako przesunięcie (0 DSP) | 25 | 93,45% | 345 419 | 740 524 | 3 454 | 340 077 |
| V3 + 8 neuronów równolegle (P1=8, P2=10) | 25 | 93,45% | 44 539 | 93 861 | 445 | 340 077 |
| V4 + mniej kroków czasu (T=15) | 15 | 93,40% | 26 718 | 56 744 | 267 | 203 998 |
| V5 + mniej kroków czasu (T=10) | 10 | 93,40% | 17 808 | 37 735 | 178 | 135 959 |

* Średnio aktywnych jest 103 z 784 wejść na krok (13%) i ~46 ze 128 neuronów ukrytych,
  dlatego tryb zdarzeniowy daje ~7,5× mniej taktów bez zmiany wyniku.
* W trybie zdarzeniowym koszt rośnie liniowo z liczbą impulsów: przy P1 = 8 wychodzi
  ≈ 16 taktów na impuls wejściowy + ~3 100 (2000 obrazów) (`wyniki/takty_vs_impulsy.png`). W trybie
  gęstym koszt jest stały.
* Wzrost P1 skaluje się prawie liniowo do ~16. Dalej dominuje stała część: odczyt słów
  (2 takty × 25 słów × T) i warstwa 2 (prawo Amdahla). P1 = 128 daje tylko 59,2×.
* Dokładność a T: T = 1 → 87,4%, T = 2 → 92,3%, T = 5 → 93,4%, T = 25 → 93,5%.
  Szczegóły w `wyniki/sweep.md`.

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

## Co zostało do zrobienia u ciebie

1. `python scripts/train_snn.py` na pełnym MNIST, potem `pytest`, `test_net.py`, `sweep.py`.
2. Vivado: synteza `hdl_out/*.v` (LUT, timing, f_max). Opcjonalnie symulacja Verilogu
   (Vivado sim / iverilog) z tymi samymi wektorami co w `test_net.py`.
3. Prototyp (L07), np. PYNQ-Z2: kodowanie impulsami na ARM, transfer słów przez DMA/AXI,
   odczyt liczników.
4. Możliwe dalsze ulepszenia: potokowanie warstw (L2 liczy krok t, a L1 już t+1),
   prefetch słowa wejściowego (−2 takty/słowo), koder impulsów LFSR w układzie,
   wagi int4.
