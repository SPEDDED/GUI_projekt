"""Pojedynczy obraz czarnej dziury z dyskiem, z własnymi ustawieniami.

Domyślnie obraz jest realistyczny: gwiazdy w tle i dysk w barwach wynikających
z temperatury. Tryby diagnostyczne trzeba włączyć świadomie (--preset diagnostyka).

Przykłady (w katalogu etapu):
    python render.py                                  # realistyczny obraz
    python render.py --preset bez-grawitacji          # ta sama scena, światło leci prosto
    python render.py --preset bez-dysku               # sama czarna dziura (jak w etapie 2)
    python render.py --preset diagnostyka             # szachownica na dysku + koło barw
    python render.py --inkl 30 --r 15                 # wyżej i bliżej
    python render.py --temp 9000 --r-zew 18           # gorętszy i większy dysk
    python render.py --przezroczystosc 0.5            # półprzezroczysty dysk
    python render.py --szer 1280 --wys 720 --plik duzy.png
"""

import argparse
from pathlib import Path

from bh import render as R
from bh.dysk import Dysk
from bh.kamera import Kamera
from bh.niebo import wczytaj_panorame

KATALOG = Path(__file__).resolve().parent

PRESETY = {
    "realistyczny":   dict(niebo="gwiazdy", grawitacja=True, dysk="temperatura"),
    "bez-grawitacji": dict(niebo="gwiazdy", grawitacja=False, dysk="temperatura"),
    "bez-dysku":      dict(niebo="gwiazdy", grawitacja=True, dysk=None),
    "diagnostyka":    dict(niebo="kolo", grawitacja=True, dysk="szachownica"),
}


def main():
    p = argparse.ArgumentParser(description="Renderer czarnej dziury Schwarzschilda z dyskiem (CPU).")
    p.add_argument("--preset", choices=PRESETY, default="realistyczny")
    p.add_argument("--backend", choices=["cpu"], default="cpu",
                   help="na razie tylko CPU (GPU w kolejnym etapie)")
    p.add_argument("--niebo", choices=["gwiazdy", "kolo", "siatka"],
                   help="zmień tło z presetu (kolo i siatka to tła diagnostyczne)")
    p.add_argument("--panorama", type=Path, help="zdjęcie nieba 2:1 zamiast tła z presetu")
    # kamera
    p.add_argument("--r", type=float, default=25.0, help="odległość kamery [r_s], > 1,5")
    p.add_argument("--inkl", type=float, default=8.0, help="kąt kamery nad płaszczyzną dysku [°]")
    p.add_argument("--azymut", type=float, default=0.0, help="obrót kamery wokół osi z [°]")
    p.add_argument("--fov", type=float, default=60.0, help="poziome pole widzenia [°]")
    p.add_argument("--szer", type=int, default=640)
    p.add_argument("--wys", type=int, default=360)
    # dysk
    p.add_argument("--r-zew", type=float, default=12.0, help="zewnętrzny promień dysku [r_s]")
    p.add_argument("--temp", type=float, default=5000.0, help="najwyższa temperatura dysku [K]")
    p.add_argument("--przezroczystosc", type=float, default=0.0,
                   help="0 – dysk nieprzezroczysty, 0,5 – przepuszcza połowę światła")
    p.add_argument("--ekspozycja", type=float, default=1.5, help="jasność obrazu dysku")
    # obliczenia
    p.add_argument("--k", type=float, default=R.K_RENDER, help="krok RK4: dt = k·r")
    p.add_argument("--plik", type=Path, help="gdzie zapisać PNG (domyślnie wyniki/render_<preset>.png)")
    a = p.parse_args()

    if a.r <= 1.5:
        p.error("kamera musi stać dalej niż sfera fotonowa (r > 1,5)")
    if not 0.0 <= a.przezroczystosc < 1.0:
        p.error("przezroczystość musi być w zakresie [0, 1)")

    ustaw = PRESETY[a.preset]
    niebo = wczytaj_panorame(a.panorama) if a.panorama else (a.niebo or ustaw["niebo"])
    dysk = None
    if ustaw["dysk"] is not None:
        dysk = Dysk(r_zew=a.r_zew, t_max=a.temp, nieprzezroczystosc=1.0 - a.przezroczystosc,
                    wyglad=ustaw["dysk"], ekspozycja=a.ekspozycja)
    kam = Kamera(r=a.r, inklinacja=a.inkl, azymut=a.azymut, fov=a.fov, szer=a.szer, wys=a.wys)

    print(f"Renderuję {a.szer}×{a.wys} ({a.szer * a.wys} promieni), preset: {a.preset}")
    obraz, wynik = R.renderuj(kam, niebo=niebo, grawitacja=ustaw["grawitacja"], dysk=dysk,
                              k=a.k, postep=R.pasek_postepu("śledzenie"))
    print(f"\r  gotowe w {wynik['czas']:.1f} s" + " " * 20)

    plik = a.plik or KATALOG / "wyniki" / f"render_{a.preset}.png"
    plik.parent.mkdir(parents=True, exist_ok=True)
    R.zapisz_png(obraz, plik)
    print(f"Zapisano: {plik}")


if __name__ == "__main__":
    main()
