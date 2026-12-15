"""Renderer CPU: jeden promień na piksel, śledzony wstecz od kamery.

Dla każdego piksela:
  1. kamera daje kierunek patrzenia (kamera.py),
  2. promień leci wstecz po zakrzywionym torze – ten sam RK4 co w etapie 1 (physics.py),
     a po każdym kroku sprawdzamy, czy nie przeciął dysku (dysk.py),
  3. trafił w dysk       -> kolor gorącej materii w tym miejscu,
     wpadł pod horyzont  -> piksel czarny (cień),
     uciekł daleko       -> kolor nieba w kierunku, w którym odleciał (niebo.py).

Wszystkie piksele liczone są naraz (tablice NumPy), tak jak wiele promieni w etapie 1.
"""

import time

import numpy as np

from . import physics as fiz
from .dysk import Rejestrator, kolor_trafien, lambda_z, przeciecie_prostej
from .kamera import promienie_kamery
from .niebo import niebo_kolo_barw, niebo_siatka, probkuj, tekstura_gwiazd

K_RENDER = 0.02     # krok dt = k·r; błąd ~1e-8 rad, a piksel to ~1e-3 rad – zapas ogromny


def sledz_piksele(kamera, grawitacja=True, dysk=None, k=K_RENDER, max_krokow=20_000,
                  postep=None):
    """Śledzi promienie wszystkich pikseli. Zwraca słownik tablic (wys, szer, ...).

    dysk – obiekt Dysk albo None (sama czarna dziura na tle nieba).
    """
    x0, v0 = promienie_kamery(kamera, grawitacja=grawitacja)
    n = len(x0)
    ksztalt = (kamera.wys, kamera.szer)
    start = time.perf_counter()
    rej = Rejestrator(n, dysk) if dysk is not None else None

    if grawitacja:
        r_ucieczki = max(200.0, 4.0 * kamera.r)
        w = fiz.sledz(x0, v0, k=k, r_ucieczki=r_ucieczki, max_krokow=max_krokow,
                      postep=postep, przy_kroku=rej)
        status, v_kon, kroki = w["status"], w["v"], w["kroki"]
    else:
        status, v_kon, kroki = _prosto(x0, v0, rej)

    wynik = {
        "status": status.reshape(ksztalt),
        "kierunek": (v_kon / np.linalg.norm(v_kon, axis=1, keepdims=True)).reshape(ksztalt + (3,)),
        "kroki": kroki.reshape(ksztalt),
        "czas": time.perf_counter() - start,
        "za_dziura": -kamera.pozycja() / kamera.r,
        "kamera_poz": kamera.pozycja(),
        "r_kam": kamera.r,
        "grawitacja": grawitacja,
        "lambda_z": lambda_z(x0, v0).reshape(ksztalt) if grawitacja else None,
    }
    if rej is not None:
        wynik.update(rej.wyniki(ksztalt))
    return wynik


def _prosto(x0, v0, rej):
    """Bez grawitacji: promień leci prosto – trafia w kulę r = 1, w dysk albo w niebo."""
    n = len(x0)
    d = v0 / np.linalg.norm(v0, axis=1, keepdims=True)
    t_min = -np.einsum("ij,ij->i", x0, d)                      # najbliższy punkt prostej
    najblizej = x0 + np.maximum(t_min, 0)[:, None] * d
    trafia_kule = np.einsum("ij,ij->i", najblizej, najblizej) < fiz.R_S ** 2
    # odległość do kuli: t_min − √(1 − odległość²)
    t_kuli = np.where(trafia_kule, t_min - np.sqrt(np.clip(
        fiz.R_S ** 2 - np.einsum("ij,ij->i", najblizej, najblizej), 0, None)), np.inf)
    status = np.where(trafia_kule, fiz.POCHLONIETY, fiz.UCIEKL)

    if rej is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            t_pl = -x0[:, 2] / d[:, 2]
        przec = np.isfinite(t_pl) & (t_pl > 0) & (t_pl < t_kuli)
        p_pl = x0 + np.where(przec, t_pl, 0)[:, None] * d
        rej.r1[przec] = np.sqrt(p_pl[przec, 0] ** 2 + p_pl[przec, 1] ** 2)
        rej.n_przeciec[przec] = 1
        p, t = przeciecie_prostej(x0, d, rej.dysk)
        traf = np.isfinite(t) & (t < t_kuli)
        rej.trafienia[traf, 0] = p[traf]
        rej.rzad[traf, 0] = 1
        rej.n_trafien[traf] = 1
        if rej.dysk.nieprzezroczystosc >= 1.0:
            status = np.where(traf, fiz.W_DYSKU, status)
    return status, d, np.ones(n, dtype=int)


def koloruj(wynik, niebo="gwiazdy", dysk=None):
    """Zamienia wynik śledzenia na obraz RGB (wys, szer, 3) o wartościach 0–1.

    niebo: "gwiazdy", "kolo", "siatka" albo tablica-tekstura (np. z wczytaj_panorame).
    dysk:  ten sam obiekt Dysk, który był użyty przy śledzeniu (albo None).
    """
    d = wynik["kierunek"]
    if isinstance(niebo, str) and niebo == "siatka":
        obraz = niebo_siatka(d)
    elif isinstance(niebo, str) and niebo == "kolo":
        obraz = niebo_kolo_barw(d, os=wynik.get("za_dziura", (-1.0, 0.0, 0.0)))
    elif isinstance(niebo, str) and niebo == "gwiazdy":
        obraz = probkuj(tekstura_gwiazd(), d)
    elif isinstance(niebo, str):
        raise ValueError(f"nieznane tło nieba: {niebo!r} (dostępne: siatka, kolo, gwiazdy)")
    else:
        obraz = probkuj(niebo, d)
    obraz[wynik["status"] != fiz.UCIEKL] = 0.0           # cień (i rzadkie promienie z limitem)
    if dysk is not None and "n_trafien" in wynik:
        kolor_d, przepuszcza = kolor_trafien(wynik["trafienia"], wynik["n_trafien"], dysk,
                                             wynik.get("kamera_poz"), wynik.get("lambda_z"),
                                             wynik.get("r_kam"))
        obraz = kolor_d + przepuszcza[..., None] * obraz
    return np.clip(obraz, 0, 1)


def renderuj(kamera, niebo="gwiazdy", grawitacja=True, dysk=None, k=K_RENDER, postep=None):
    """Śledzenie + kolorowanie w jednym wywołaniu. Zwraca (obraz, wynik)."""
    wynik = sledz_piksele(kamera, grawitacja=grawitacja, dysk=dysk, k=k, postep=postep)
    return koloruj(wynik, niebo, dysk), wynik


def pasek_postepu(nazwa):
    """Funkcja do parametru postep: wypisuje postęp co 10%."""
    ostatni = [-1]

    def f(ulamek):
        proc = int(ulamek * 10) * 10
        if proc != ostatni[0]:
            ostatni[0] = proc
            print(f"\r  {nazwa}: {proc:3d}% promieni gotowe ", end="", flush=True)
    return f


def zapisz_png(obraz, sciezka):
    from PIL import Image
    Image.fromarray((np.clip(obraz, 0, 1) * 255 + 0.5).astype(np.uint8)).save(sciezka)


# =============================================================================
# Pomiary na obrazie (do testów)
# =============================================================================

def promien_cienia_px(wynik):
    """Promień cienia w pikselach liczony z pola: N czarnych pikseli = π R²."""
    return np.sqrt(np.count_nonzero(wynik["status"] == fiz.POCHLONIETY) / np.pi)


def promien_cienia_teoria_px(kamera, grawitacja=True):
    """Ten sam promień ze wzoru: kąt ψ cienia -> na ekranie R = f · tan ψ."""
    if grawitacja:
        psi = fiz.promien_cienia_teoria(kamera.r)
    else:
        psi = np.arcsin(fiz.R_S / kamera.r)
    return kamera.ogniskowa_px() * np.tan(psi)


def okraglosc_cienia(wynik):
    """Stosunek osi elipsy dopasowanej do cienia (1,0 = idealne koło)."""
    w, k = np.nonzero(wynik["status"] == fiz.POCHLONIETY)
    kow = np.cov(np.vstack([k, w]))
    l = np.linalg.eigvalsh(kow)
    return np.sqrt(l[1] / l[0])


def symetria_obrotowa(kamera, psi_deg, n_kierunkow=36, k=K_RENDER):
    """Sprawdza, że czarna dziura działa tak samo w każdym kierunku dookoła środka obrazu.

    Wysyła n_kierunkow promieni pod tym samym kątem psi od środka obrazu, ale obróconych
    wokół osi kamera–dziura (co 360°/n). Dla każdego liczy:
      delta – jak daleko od punktu "za dziurą" trafił na niebie,
      obrot – o ile obrócony jest punkt nieba względem kierunku piksela (0° albo 180°).
    Zwraca (rozrzut delta [°], średnia delta [°], obrót [°], rozrzut obrotu [°]).
    """
    przod, prawo, gora = kamera.osie()
    psi = np.radians(psi_deg)
    beta = np.linspace(0, 2 * np.pi, n_kierunkow, endpoint=False)
    n = (np.cos(psi) * przod[None, :]
         + np.sin(psi) * (np.cos(beta)[:, None] * prawo + np.sin(beta)[:, None] * gora))
    x0, v0 = promienie_kamery(kamera, n)
    w = fiz.sledz(x0, v0, k=k, r_ucieczki=1e4)
    if np.any(w["status"] != fiz.UCIEKL):
        raise ValueError("promień wpadł do dziury – wybierz większe psi")
    v = w["v"] / np.linalg.norm(w["v"], axis=1, keepdims=True)
    delta = np.degrees(np.arccos(np.clip(v @ przod, -1, 1)))
    phi = np.arctan2(v @ gora, v @ prawo)
    obrot = np.degrees((phi - beta) % (2 * np.pi))
    obrot = np.where(obrot > 359.0, obrot - 360.0, obrot)
    return delta.max() - delta.min(), delta.mean(), np.median(obrot), obrot.max() - obrot.min()


def promien_okregu_na_dysku_px(wynik, R):
    """Promień w pikselach, pod jakim widać okrąg o promieniu R na płaszczyźnie dysku
    (dla kamery nad biegunem). Liczony z pola: piksele, których promień przeciął
    płaszczyznę bliżej niż R (albo wpadł do dziury, zanim ją przeciął) = π·R_px².
    """
    r1 = wynik["r1"]
    wewnatrz = (r1 < R) | (np.isnan(r1) & (wynik["status"] == fiz.POCHLONIETY))
    return np.sqrt(np.count_nonzero(wewnatrz) / np.pi)


def promien_okregu_na_dysku_teoria_px(kamera, R):
    """To samo ze wzoru: kąt z dokładnej całki (physics.kat_dla_promienia_dysku)."""
    return kamera.ogniskowa_px() * np.tan(fiz.kat_dla_promienia_dysku(kamera.r, R))


def renderuj_scene(scena, szer, wys, postep=None):
    """Renderer CPU dla obiektu Scena (bh/scena.py). Zwraca (obraz 0–1, wynik)."""
    dysk = scena.obiekt_dysku()
    wynik = sledz_piksele(scena.kamera(szer, wys), grawitacja=scena.grawitacja, dysk=dysk,
                          k=scena.k, max_krokow=scena.max_krokow, postep=postep)
    return koloruj(wynik, scena.niebo, dysk), wynik
