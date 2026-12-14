# Relatywistyczny ray tracing czarnej dziury – etap 3: dysk akrecyjny

Projekt z kursu *Grafika komputerowa i GUI*. W etapie 2 z każdego piksela wychodził
promień, który albo wpadał do dziury (czarny), albo odlatywał w niebo. Teraz wokół
dziury krąży **cienki dysk gorącej materii**: po każdym kroku RK4 sprawdzamy, czy
promień przeciął płaszczyznę dysku, a jeśli trafił w dysk – piksel dostaje kolor
materii o temperaturze panującej w tym miejscu.

Domyślnie obraz jest **realistyczny** (gwiazdy w tle, barwy z temperatury).
Tryby diagnostyczne (szachownica na dysku, koło barw na niebie) włącza się osobno.

| Plik | Co robi |
|---|---|
| `bh/dysk.py` | **nowy:** wykrywanie przecięć z dyskiem, temperatura, barwa ciała doskonale czarnego |
| `bh/physics.py` | RK4 (z etapu 1) + `przy_kroku` w `sledz` + dokładna całka punktu przecięcia |
| `bh/render.py` | renderer CPU: niebo + dysk, pomiary krawędzi dysku |
| `bh/kamera.py`, `bh/niebo.py` | kamera i tło (z etapu 2) |
| `etap3_dysk.py` | obrazy do prezentacji i tabela testów → `wyniki/` |
| `render.py` | pojedynczy obraz z własnymi ustawieniami (`--help`) |
| `etap1_geodezyjne.py`, `etap2_obraz.py` | skrypty z poprzednich etapów (bez zmian) |
| `tests/` | testy automatyczne (pytest): 37 z etapów 1–2 + 13 nowych |

## Uruchomienie

```bash
pip install -r requirements.txt

python etap3_dysk.py                          # wszystkie obrazy + testy (ok. 20 s)
python render.py                              # jeden realistyczny obraz
python render.py --preset bez-grawitacji      # ta sama scena, światło leci prosto
python render.py --preset diagnostyka         # TRYB DIAGNOSTYCZNY: szachownica na dysku
python render.py --inkl 30 --temp 9000        # wyżej, gorętszy dysk
python render.py --przezroczystosc 0.5        # półprzezroczysty dysk
python -m pytest                              # testy (ok. 15 s)
```

## Wyniki

| Plik | Zawartość |
|---|---|
| `wyniki/obraz_dysk.png` | czarna dziura z dyskiem (realistyczny) |
| `wyniki/porownanie_dysk.png` | ta sama scena bez grawitacji i z grawitacją |
| `wyniki/dysk_z_gory.png` | dysk widziany znad bieguna |
| `wyniki/dysk_diagnostyka.png` | tryb diagnostyczny: przód dysku pomarańczowy, tył niebieski |
| `wyniki/profil_temperatury.png` | temperatura i barwa dysku w zależności od odległości |
| `wyniki/testy_etap3.txt`, `.tex` | tabela testów |

Testy liczbowe:

| Test | Wynik |
|---|---|
| krawędź wewnętrzna dysku (widok z góry) vs dokładna całka | różnica 0,06 px |
| krawędź zewnętrzna dysku | różnica 0,02 px |
| punkt trafienia w dysk: RK4 + interpolacja vs całka | maks. błąd 1,1·10⁻⁴ r_s |
| łuki nad i pod cieniem = tylna połowa dysku | 24/24 i 15/15 promieni |
| najgorętsze miejsce dysku | r = 4,083 (teoria 49/36·3 = 4,083) |
| barwy ciała doskonale czarnego | 6500 K biała (5,5%), 3000 K pomarańczowa, 15 000 K niebieskawa |
| symetria lewo–prawo (bez Dopplera) | różnica 0 |

## Model dysku

- **Kształt:** nieskończenie cienki, w płaszczyźnie z = 0, od r = 3 (ISCO – najbliższa
  stabilna orbita) do r = 12 [r_s].
- **Przecięcie:** po każdym kroku RK4 sprawdzamy znak z; gdy się zmienił, punkt przecięcia
  to interpolacja liniowa między punktem przed i po kroku.
- **Temperatura:** σT⁴ ~ (1/r³)·(1 − √(r_wew/r)) (Shakura–Sunyaev), maksimum
  T_max = 5000 K w r = 49/36·r_wew.
- **Barwa:** widmo Plancka × krzywe CIE 1931 (przybliżenie Wymana i in. 2013) → sRGB.
- **Nieprzezroczystość:** domyślnie dysk zatrzymuje promień; opcjonalnie przepuszcza część
  światła, wtedy widać też trafienia z kolejnych przecięć.
- **Jeszcze bez** efektu Dopplera i grawitacyjnego przesunięcia ku czerwieni – dysk świeci
  tak samo z każdej strony (etap rozszerzeń).

## Następny etap

Etap 4: interfejs graficzny i przyspieszenie obliczeń (GPU).
