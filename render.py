"""Pojedynczy obraz czarnej dziury do pliku PNG (bez okna).

Domyślnie obraz jest realistyczny: gwiazdy, dysk w barwach z temperatury, efekty barwne
(Doppler + grawitacyjne przesunięcie ku czerwieni). Podgląd na żywo: python app.py

Przykłady (w katalogu etapu):
    python render.py                                   # CPU, 640×360
    python render.py --backend gpu --szer 1920 --wys 1080
    python render.py --preset "Bez efektów barwnych"
    python render.py --efekty grawitacyjne             # tylko przesunięcie grawitacyjne
    python render.py --inkl 30 --r 15 --temp 9000
"""

import argparse
from pathlib import Path

from bh import render as R
from bh.scena import DOMYSLNY, PRESETY

KATALOG = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description="Renderer czarnej dziury Schwarzschilda (CPU lub GPU).")
    p.add_argument("--preset", choices=list(PRESETY), default=DOMYSLNY)
    p.add_argument("--backend", choices=["cpu", "gpu"], default="cpu",
                   help="cpu – NumPy (wzorzec), gpu – shader GLSL (szybko, wymaga OpenGL 3.3)")
    p.add_argument("--efekty", choices=["pelne", "grawitacyjne", "brak"])
    p.add_argument("--niebo", choices=["gwiazdy", "kolo", "siatka"])
    p.add_argument("--r", type=float, help="odległość kamery [r_s], > 1,5")
    p.add_argument("--inkl", type=float, help="kąt kamery nad płaszczyzną dysku [°]")
    p.add_argument("--azymut", type=float, help="obrót kamery wokół osi z [°]")
    p.add_argument("--fov", type=float, help="poziome pole widzenia [°]")
    p.add_argument("--r-zew", type=float, help="zewnętrzny promień dysku [r_s]")
    p.add_argument("--temp", type=float, help="najwyższa temperatura dysku [K]")
    p.add_argument("--przezroczystosc", type=float, help="0 – nieprzezroczysty, 0,5 – połowa")
    p.add_argument("--ekspozycja", type=float, help="jasność obrazu dysku")
    p.add_argument("--k", type=float, help="krok RK4: dt = k·r")
    p.add_argument("--szer", type=int, default=640)
    p.add_argument("--wys", type=int, default=360)
    p.add_argument("--plik", type=Path, help="gdzie zapisać PNG (domyślnie wyniki/render_<backend>.png)")
    a = p.parse_args()

    zmiany = {nazwa: w for nazwa, w in [
        ("efekty", a.efekty), ("niebo", a.niebo), ("r", a.r), ("inklinacja", a.inkl),
        ("azymut", a.azymut), ("fov", a.fov), ("r_zew", a.r_zew), ("t_max", a.temp),
        ("ekspozycja", a.ekspozycja), ("k", a.k)] if w is not None}
    if a.przezroczystosc is not None:
        zmiany["nieprzezroczystosc"] = 1.0 - a.przezroczystosc
    scena = PRESETY[a.preset].zmien(**zmiany)
    if scena.r <= 1.5:
        p.error("kamera musi stać dalej niż sfera fotonowa (r > 1,5)")

    print(f"Renderuję {a.szer}×{a.wys} ({a.szer * a.wys} promieni), {a.backend.upper()}, "
          f"preset: {a.preset}")
    if a.backend == "gpu":
        from bh.gpu import RendererGPU, utworz_kontekst
        gpu = RendererGPU(utworz_kontekst())
        print(f"  karta: {gpu.ctx.info.get('GL_RENDERER', '?')}")
        obraz, _, czas = gpu.renderuj(scena, a.szer, a.wys)
    else:
        obraz, wynik = R.renderuj_scene(scena, a.szer, a.wys, postep=R.pasek_postepu("śledzenie"))
        czas = wynik["czas"]
    print(f"\r  gotowe w {czas:.2f} s" + " " * 30)

    plik = a.plik or KATALOG / "wyniki" / f"render_{a.backend}.png"
    plik.parent.mkdir(parents=True, exist_ok=True)
    R.zapisz_png(obraz, plik)
    print(f"Zapisano: {plik}")


if __name__ == "__main__":
    main()
