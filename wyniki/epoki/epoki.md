# Porównanie liczby epok (MNIST (60000/10000), ukryte=128, T=25, beta=0.875, seed=0)

Dokładność na pełnym zbiorze testowym. int8 = model bit w bit jak sprzęt (wariant V3, kodowanie jak w sweep.py).

| Epoki | Strata | Dokładność float | Dokładność int8 | Impulsy wej./krok | Impulsy ukryte/krok | Czas epoki [s] |
|---|---|---|---|---|---|---|
| 1 | 1,5829 | 94,57% | 94,63% | 103 | 47,5 | 34 |
| 2 | 1,5139 | 95,50% | 95,43% | 103 | 47,5 | 34 |
| 3 | 1,5026 | 96,06% | 96,10% | 103 | 47,4 | 33 |
| 4 | 1,4967 | 96,62% | 96,66% | 103 | 45,5 | 35 |
| 5 | 1,4930 | 96,51% | 96,56% | 103 | 46,1 | 32 |
