# Wyniki wariantów (MNIST test (10000), ocenianych obrazów: 10000, IW = 32)

Wagi trenowane na: MNIST (60k/10k); dokładność float po treningu: 0.9569.

Takty = obliczenia obu warstw na obraz (bez transferu wejścia); czas przy 100 MHz.

## Cykl ulepszania (jedna zmiana na wariant)

| Wariant | T | Dokładność | Takty/obraz (śr.) | Takty max | Czas/obraz [µs] | Dodawania/obraz |
|---|---|---|---|---|---|---|
| V0 punkt odniesienia: gęsto, P=1, upływ z mnożeniem | 25 | 0.9573 | 2 545 950 | 2 545 950 | 25 460 | 2 540 800 |
| V1 + zdarzeniowo (tylko aktywne wejścia) | 25 | 0.9573 | 347 883 | 833 254 | 3 479 | 342 544 |
| V2 + upływ jako przesunięcie (0 DSP) | 25 | 0.9570 | 347 903 | 833 274 | 3 479 | 342 564 |
| V3 + 8 neuronów równolegle (P1=8, P2=10) | 25 | 0.9570 | 44 850 | 105 509 | 448 | 342 564 |
| V4 + mniej kroków czasu (T=15) | 15 | 0.9569 | 26 903 | 63 181 | 269 | 205 475 |
| V5 + mniej kroków czasu (T=10) | 10 | 0.9563 | 17 933 | 42 102 | 179 | 136 957 |

Średnio 103 z 784 wejść aktywnych na krok (13.2%), 45.7 z 128 neuronów ukrytych.

## Równoległość P1 (warstwa 1; zdarzeniowo, upływ shift, T = 25)

| P1 | G = 128/P1 | Takty/obraz (śr.) | Przyspieszenie wobec P1=1 |
|---|---|---|---|
| 1 | 128 | 337 407 | 1.0× |
| 2 | 64 | 170 231 | 2.0× |
| 4 | 32 | 86 644 | 3.9× |
| 8 | 16 | 44 850 | 7.5× |
| 16 | 8 | 23 953 | 14.1× |
| 32 | 4 | 13 504 | 25.0× |
| 64 | 2 | 8 280 | 40.7× |
| 128 | 1 | 5 668 | 59.5× |

## Dokładność w funkcji liczby kroków czasu T (upływ shift)

| T | Dokładność | Takty/obraz (P1=8) |
|---|---|---|
| 1 | 0.9174 | 1 784 |
| 2 | 0.9480 | 3 579 |
| 3 | 0.9529 | 5 373 |
| 5 | 0.9556 | 8 961 |
| 8 | 0.9563 | 14 343 |
| 10 | 0.9563 | 17 933 |
| 15 | 0.9569 | 26 903 |
| 20 | 0.9565 | 35 877 |
| 25 | 0.9570 | 44 850 |
| 30 | 0.9571 | 53 820 |
