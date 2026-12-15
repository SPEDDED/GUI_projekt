"""Opis całej sceny w jednym miejscu: kamera, dysk, tło i ustawienia obliczeń.

Z tego samego obiektu Scena korzystają: renderer CPU (bh/render.py), renderer GPU
(bh/gpu.py) i aplikacja okienkowa (app.py). Dzięki temu oba renderery liczą dokładnie
tę samą scenę i można je ze sobą porównać.
"""

from dataclasses import dataclass, replace

from . import physics as fiz
from .dysk import Dysk
from .kamera import Kamera


@dataclass
class Scena:
    # kamera
    r: float = 25.0                 # odległość od środka [r_s]
    inklinacja: float = 8.0         # kąt nad płaszczyzną dysku [°]
    azymut: float = 0.0             # obrót wokół osi z [°]
    fov: float = 60.0               # poziome pole widzenia [°]
    # dysk
    dysk: bool = True
    r_wew: float = fiz.R_ISCO
    r_zew: float = 12.0
    t_max: float = 5000.0
    nieprzezroczystosc: float = 1.0
    wyglad: str = "temperatura"     # "temperatura" albo "szachownica" (diagnostyka)
    efekty: str = "pelne"           # "pelne", "grawitacyjne", "brak"
    ekspozycja: float = 0.6
    # tło i fizyka
    niebo: str = "gwiazdy"          # "gwiazdy", "kolo", "siatka"
    grawitacja: bool = True
    # obliczenia
    k: float = 0.02                 # krok RK4: dt = k·r
    max_krokow: int = 4000

    def kamera(self, szer, wys):
        return Kamera(r=self.r, inklinacja=self.inklinacja, azymut=self.azymut, fov=self.fov,
                      szer=szer, wys=wys)

    def obiekt_dysku(self):
        if not self.dysk:
            return None
        return Dysk(r_wew=self.r_wew, r_zew=self.r_zew, t_max=self.t_max,
                    nieprzezroczystosc=self.nieprzezroczystosc, wyglad=self.wyglad,
                    efekty=self.efekty, ekspozycja=self.ekspozycja)

    def zmien(self, **zmiany):
        return replace(self, **zmiany)


# Gotowe ustawienia. Domyślny jest realistyczny – tryb diagnostyczny trzeba wybrać świadomie.
PRESETY = {
    "Realistyczny":              Scena(),
    "Bez efektów barwnych":      Scena(efekty="brak", ekspozycja=1.5),
    "Bez grawitacji":            Scena(grawitacja=False, efekty="brak", ekspozycja=1.5),
    "Widok z góry":              Scena(r=20.0, inklinacja=89.0, fov=80.0),
    "Blisko, nad dyskiem":       Scena(r=12.0, inklinacja=18.0, fov=75.0, r_zew=15.0),
    "Sama czarna dziura":        Scena(dysk=False),
    "Diagnostyka (szachownica)": Scena(wyglad="szachownica", niebo="kolo", efekty="brak"),
}
DOMYSLNY = "Realistyczny"
