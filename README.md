# Relatywistyczny ray tracing czarnej dziury Schwarzschilda

Projekt z kursu *Grafika komputerowa i GUI* (Politechnika Wrocławska). Program generuje
obraz **nierotującej** czarnej dziury (metryka Schwarzschilda) z cienkim dyskiem
akrecyjnym na tle gwiazd metodą śledzenia promieni (ray tracing). Światło nie biegnie
po prostych: tor każdego promienia jest liczony numerycznie (RK4) zgodnie z ogólną
teorią względności.

![Aplikacja z podglądem na żywo](wyniki/zrzut_aplikacji.png)

## Stan projektu: etap 4

| Etap | Zakres | Główny plik |
|---|---|---|
| 1 | tory promieni w 2D, testy RK4 | `etap1_geodezyjne.py` |
| 2 | kamera, jeden promień na piksel, tło nieba | `etap2_obraz.py` |
| 3 | dysk akrecyjny: przecięcia, temperatura, barwa | `etap3_dysk.py` |
| **4** | **efekty barwne (Doppler + grawitacja), renderer GPU, aplikacja z podglądem na żywo** | `app.py`, `etap4_barwy.py` |

**Nowe w etapie 4:**
- **Efekty barwne.** Materia dysku krąży wokół dziury, więc strona lecąca do nas jest
  jaśniejsza i bardziej niebieska (efekt Dopplera). Do tego światło traci energię,
  wydostając się z pola grawitacyjnego (grawitacyjne przesunięcie ku czerwieni).
- **Renderer GPU.** Ten sam algorytm co na CPU, zapisany jako shader GLSL (OpenGL 3.3,
  biblioteka `moderngl`). Każdy piksel jest liczony równolegle.
- **Aplikacja okienkowa** (PySide6). Podgląd na żywo, sterowanie kamerą myszą, panel
  parametrów, gotowe ustawienia, zapis PNG w wybranej rozdzielczości.

Domyślnie wszystko jest realistyczne. Tła i wygląd diagnostyczne (szachownica, koło
barw, siatka) włącza się osobno.

## Szybki start

Wymagania: Python 3.10–3.13 i karta graficzna z OpenGL 3.3 (każda zintegrowana od ok. 2012 r.).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python app.py                  # aplikacja z podglądem na żywo (GPU)
python etap4_barwy.py          # obrazy i testy etapu 4 -> wyniki/
python render.py --backend gpu --szer 1920 --wys 1080   # jeden obraz do pliku
python -m pytest               # wszystkie testy (67)
```

**Sterowanie w aplikacji:**
- przeciągnięcie lewym przyciskiem: obrót kamery,
- kółko: odległość,
- Ctrl + kółko: pole widzenia,
- panel po prawej: wszystkie parametry,
- pasek stanu: karta graficzna, rozdzielczość, czas klatki.

Podczas ruchu podgląd liczy się w obniżonej rozdzielczości, a po chwili bezruchu w pełnej.
Na słabej karcie ustaw *Podgląd: 50%* albo zwiększ *Krok RK4*.

## Struktura

```
app.py              aplikacja okienkowa (PySide6 + QOpenGLWidget + moderngl)
render.py           jeden obraz do pliku, --backend cpu|gpu
etap1..4_*.py       skrypty etapów: obrazy do prezentacji + tabela testów -> wyniki/
bh/
  physics.py        równanie toru, RK4, wzory teoretyczne do testów
  kamera.py         kamera: osie, kierunek promienia każdego piksela
  niebo.py          tło: gwiazdy (proceduralne), koło barw, siatka, panorama
  dysk.py           dysk: przecięcia, temperatura, barwa, efekty barwne
  render.py         renderer CPU (NumPy) – wersja wzorcowa
  gpu.py            renderer GPU: tekstury, uniformy, liczenie kafelkami
  scena.py          opis sceny (wspólny dla CPU, GPU i aplikacji) + presety
  shadery/
    promienie.frag  ray tracing w GLSL (jeden piksel = jeden promień)
    ekran.vert      prostokąt na cały ekran
    wyswietl.frag   wyświetlenie gotowego obrazu w oknie
tests/              pytest: fizyka, kamera, dysk, efekty barwne, zgodność GPU–CPU
```

## Jak powstaje obraz

Jednostki: G = c = 1, promień horyzontu r_s = 1 (masa M = ½).
Ważne promienie: horyzont r = 1, sfera fotonowa r = 1,5, ISCO r = 3.

1. **Kamera.** Stoi nieruchomo w odległości r i patrzy na środek dziury. Kierunek
   piksela to wektor od „oka” do środka piksela na ekranie odległym o f = (szer/2)/tan(fov/2).
   Kąt mierzony przez kamerę zamieniamy na kierunek na „płaskiej mapie”, skracając
   składową radialną o √(1 − 1/r). Dzięki temu parametr zderzenia wynosi
   b = r·sin ψ / √(1 − 1/r), jak w OTW.
2. **Tor promienia.** Tor światła spełnia u'' + u = (3/2)u² (u = 1/r). Taki sam kształt
   ma tor punktu przyciąganego siłą ~1/r⁴, więc całkujemy
   `x'' = −(3/2) h² x / |x|⁵`, gdzie h = |x × x'| = const.
   RK4 z krokiem dt = k·r (k = 0,02), śledzenie wstecz od kamery.
3. **Koniec promienia:**
   - r < 1: cień (czarny),
   - r > max(200, 4·r_kam) i promień się oddala: niebo,
   - trafienie w dysk: kolor dysku.
4. **Dysk.** Leży w płaszczyźnie z = 0, od r = 3 (ISCO) do r = 12. Po każdym kroku
   sprawdzamy zmianę znaku z. Punkt przecięcia liczymy interpolacją
   t = z₀/(z₀ − z₁), p = x₀ + t(x₁ − x₀).
5. **Temperatura i barwa.** σT⁴ ~ r⁻³(1 − √(3/r)) (Shakura–Sunyaev), maksimum
   T_max = 5000 K w r = 49/36·3 ≈ 4,08. Barwę liczymy z widma Plancka i krzywych CIE 1931
   (przybliżenie Wymana i in.), przeliczonych na sRGB. Tablica barw jest liczona raz (LUT).
6. **Efekty barwne.** Materia krąży z Ω = √(M/r³), przeciwnie do wskazówek zegara
   patrząc z góry. Częstotliwość światła w kamerze to ν_kam = g·ν_dysk:

   ```
   g = √(1 − 3M/r) / ( √(1 − 2M/r_kam) · (1 − Ω·λ) ),     λ = L_z/E fotonu
   ```

   - √(1 − 3M/r): zegary krążącej materii chodzą wolniej (grawitacja + ruch),
   - 1 − Ω·λ: efekt Dopplera. λ to moment pędu fotonu wokół osi z, stały wzdłuż
     toru, liczony raz przy kamerze: λ = −h_z/v_∞.

   Dla ciała doskonale czarnego kamera widzi znowu widmo Plancka, tylko o temperaturze
   **T_obs = g·T** (bo I_ν/ν³ jest stałe wzdłuż promienia). Wystarczy więc pomnożyć
   temperaturę przez g. Zmienia się wtedy i barwa, i jasność (~g⁴).
   Tryby: `pelne`, `grawitacyjne` (materia nieruchoma: g = √(1 − 1/r)/√(1 − 1/r_kam)), `brak`.
7. **Niebo.** Kierunek odlotu zamieniamy na współrzędne (u, v) tekstury 2:1 naklejonej
   na nieskończenie daleką sferę. Środek tekstury leży za dziurą.

### Renderer GPU

- `promienie.frag` to przepisane na GLSL kroki 1–7. Shader uruchamia się raz dla każdego
  piksela, więc karta liczy tysiące promieni równolegle.
- Do shadera trafiają dwie tekstury: niebo z gwiazdami (ta sama co na CPU) i tablica
  barw ciała doskonale czarnego (ln T → RGB). Parametry sceny przechodzą jako uniformy.
- Obliczenia są w pojedynczej precyzji (float32). Renderer CPU (float64) jest wzorcem,
  a test `test_etap4_gpu.py` porównuje oba obrazy piksel po pikselu.
- Duże obrazy liczymy kafelkami 256×256, bo Windows resetuje sterownik, gdy jedno
  polecenie trwa ponad ok. 2 s.
- Kanał alfa niesie status promienia (cień / niebo / dysk), co przydaje się do testów.
  Dlatego przy liczeniu wyłączamy mieszanie kolorów, które Qt potrafi zostawić włączone.

### Aplikacja

- `QOpenGLWidget` daje kontekst OpenGL, a `moderngl` rysuje w nim tym samym `RendererGPU`.
- Obraz liczy się tylko po zmianie sceny, a nie w pętli 60 razy na sekundę.
- Przy ruchu myszą lub suwakiem obraz liczy się w 40% rozdzielczości, a po 0,3 s bezruchu
  w pełnej.

## Testy

`python -m pytest` uruchamia 67 testów:
- 14 z etapu 1 (fizyka),
- 23 z etapu 2 (kamera, niebo, cień),
- 13 z etapu 3 (dysk),
- 8 efektów barwnych,
- 9 zgodności GPU–CPU (pomijane, gdy brak OpenGL 3.3).

Tabela z `etap4_barwy.py`:

| Test | Wynik |
|---|---|
| widok z góry: brak Dopplera (λ = 0) | maks. \|λ\| = 6·10⁻¹⁶ |
| λ stałe wzdłuż toru | maks. różnica 1,2·10⁻⁹ |
| daleko od dziury wzór = Doppler ze szczególnej teorii względności | różnica 2,5·10⁻⁹ |
| strona zbliżająca się | średnie g: lewa 1,10, prawa 0,79 (zakres 0,48–1,42) |
| GPU vs CPU | 100% pikseli z tym samym statusem, średnia \|Δkoloru\| 0,0009 |
| GPU: promień cienia vs teoria | różnica 0,01 px |

Czas 640×360: CPU (NumPy) ok. 13 s. GPU w trybie programowym (bez karty, llvmpipe) to
0,18 s, a na prawdziwej karcie dużo mniej.

## Wyniki

| | |
|---|---|
| ![](wyniki/porownanie_efektow.png) | Bez efektów / tylko grawitacyjne / pełne |
| ![](wyniki/mapa_g.png) | Mapa g: niebieskie przesunięcie po lewej (materia leci do nas), czerwone po prawej |
| ![](wyniki/gpu_vs_cpu.png) | Obraz z CPU i z GPU oraz ich różnica × 20 |
| ![](wyniki/zrzut_aplikacji_diagnostyka.png) | Tryb diagnostyczny: przód dysku pomarańczowy, tył niebieski |

## Ograniczenia (świadome uproszczenia)

- Czarna dziura **nie rotuje** (Schwarzschild, nie Kerr).
- Dysk jest nieskończenie cienki, a profil temperatury nie ma poprawek relatywistycznych.
- Kamera stoi w miejscu, więc nie ma aberracji od ruchu obserwatora.
- Jeden promień na piksel daje aliasing przy krawędzi cienia.
- Brakuje poświaty (bloom) i mapowania tonów HDR. To zostaje na etap końcowy.

## Źródła

1. J.-P. Luminet, *Image of a spherical black hole with thin accretion disk*, A&A 75, 228–235, 1979.
2. O. James, E. von Tunzelmann, P. Franklin, K. S. Thorne, *Gravitational lensing by spinning black holes in astrophysics, and in the movie Interstellar*, CQG 32, 065001, 2015.
3. N. I. Shakura, R. A. Sunyaev, *Black holes in binary systems. Observational appearance*, A&A 24, 337–355, 1973.
4. J. B. Hartle, *Gravity: An Introduction to Einstein's General Relativity*, Addison-Wesley, 2003.
5. C. Wyman, P.-P. Sloan, P. Shirley, *Simple Analytic Approximations to the CIE XYZ Color Matching Functions*, JCGT 2(2), 2013.
