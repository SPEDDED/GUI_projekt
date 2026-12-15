"""Dysk akrecyjny: cienki pierścień gorącej materii krążącej wokół czarnej dziury.

Dysk leży w płaszczyźnie z = 0 i rozciąga się od r_wew do r_zew (w jednostkach r_s).
  r_wew = 3 – najbliższa stabilna orbita (ISCO). Bliżej materia nie może krążyć,
              tylko spada prosto do dziury, więc dysk ma tam "dziurę".

Co robi ten moduł:
  1. Rejestrator – po każdym kroku RK4 sprawdza, czy promień przeciął płaszczyznę dysku,
     i jeśli tak, gdzie dokładnie (interpolacja między punktem przed i po kroku).
  2. temperatura(r) – jak gorąca jest materia w danej odległości (profil Shakury–Sunyaeva).
  3. barwa_temperatury(T) – jaki kolor ma ciało o temperaturze T (ciało doskonale czarne,
     krzywe CIE 1931 w przybliżeniu Wymana–Sloana–Shirleya).
  4. czynnik_g – efekty barwne: o ile zmienia się częstotliwość światła w drodze
     od dysku do kamery (efekt Dopplera + grawitacyjne przesunięcie ku czerwieni).
  5. kolor_trafien – kolor piksela z trafień w dysk (+ ile tła prześwituje).

Efekty barwne (etap 4)
----------------------
Materia dysku krąży po orbitach kołowych (przeciwnie do wskazówek zegara, patrząc z góry,
czyli od +z) z prędkością kątową Keplera Ω = √(M/r³). Światło, które z niej wylatuje,
dociera do kamery z inną częstotliwością: ν_kamera = g · ν_dysk, gdzie

    g = √(1 − 3M/r) / ( √(1 − 2M/r_kam) · (1 − Ω·λ) )          (M = 1/2, r_s = 1)

  √(1 − 3M/r)    – zegary materii krążącej blisko dziury chodzą wolniej (grawitacja + ruch),
  √(1 − 2M/r_kam)– kamera też stoi w polu grawitacyjnym (dla r_kam = 25 to tylko 2%),
  1 − Ω·λ        – efekt Dopplera: λ = L_z/E to "moment pędu fotonu wokół osi z";
                   gdy foton leci w tę samą stronę, w którą pędzi materia, λ > 0 i g > 1.

Dla ciała doskonale czarnego to przesunięcie ma bardzo prostą postać: kamera widzi znowu
widmo ciała doskonale czarnego, tylko o temperaturze T_obs = g · T (to wynika z tego, że
I_ν / ν³ nie zmienia się wzdłuż promienia). Dlatego wystarczy pomnożyć temperaturę przez g –
zmienia się i barwa (niebieska / czerwona), i jasność (∝ g⁴).
"""

from dataclasses import dataclass

import numpy as np

from . import physics as fiz


@dataclass
class Dysk:
    r_wew: float = fiz.R_ISCO          # wewnętrzna krawędź [r_s]
    r_zew: float = 12.0                # zewnętrzna krawędź [r_s]
    t_max: float = 5_000.0             # najwyższa temperatura dysku [K]
    nieprzezroczystosc: float = 1.0    # 1 – dysk nieprzezroczysty, 0,5 – przepuszcza połowę
    wyglad: str = "temperatura"        # "temperatura" (realistyczny) albo "szachownica" (diagnostyka)
    ekspozycja: float = 0.6            # jak "długo naświetlamy" zdjęcie – jasność obrazu dysku
    max_trafien: int = 4               # ile przecięć z dyskiem zapamiętać na promień
    efekty: str = "pelne"              # efekty barwne: "pelne", "grawitacyjne" albo "brak"


# =============================================================================
# 1. Wykrywanie przecięć promieni z płaszczyzną dysku
# =============================================================================

class Rejestrator:
    """Przekazywany do physics.sledz jako przy_kroku.

    Po każdym kroku: jeśli współrzędna z zmieniła znak, promień przeciął płaszczyznę
    dysku gdzieś między punktem "przed" a "po". Miejsce przecięcia liczymy interpolacją
    liniową: t = z_przed / (z_przed − z_po), p = x_przed + t·(x_po − x_przed).
    Krok RK4 jest krótki (ok. 2% odległości od dziury), więc błąd jest znikomy.
    """

    def __init__(self, n, dysk):
        self.dysk = dysk
        k = dysk.max_trafien
        self.trafienia = np.full((n, k, 3), np.nan)   # punkty trafień w dysk
        self.rzad = np.full((n, k), -1)               # przy którym przecięciu płaszczyzny
        self.n_trafien = np.zeros(n, dtype=int)
        self.n_przeciec = np.zeros(n, dtype=int)      # wszystkie przecięcia płaszczyzny
        self.r1 = np.full(n, np.nan)                  # odległość od środka przy 1. przecięciu

    def __call__(self, idx, x_przed, x_po):
        z0, z1 = x_przed[:, 2], x_po[:, 2]
        przec = (z0 * z1 < 0) | ((z1 == 0) & (z0 != 0))
        stop = np.zeros(len(idx), dtype=bool)
        if not np.any(przec):
            return stop
        j = np.nonzero(przec)[0]
        t = z0[j] / (z0[j] - z1[j])
        p = x_przed[j] + t[:, None] * (x_po[j] - x_przed[j])
        p[:, 2] = 0.0
        rr = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
        ii = idx[j]

        self.n_przeciec[ii] += 1
        pierwsze = np.isnan(self.r1[ii])
        self.r1[ii[pierwsze]] = rr[pierwsze]

        traf = (rr >= self.dysk.r_wew) & (rr <= self.dysk.r_zew)
        traf &= self.n_trafien[ii] < self.dysk.max_trafien
        ih, jh = ii[traf], j[traf]
        k = self.n_trafien[ih]
        self.trafienia[ih, k] = p[traf]
        self.rzad[ih, k] = self.n_przeciec[ih]
        self.n_trafien[ih] += 1

        # dysk nieprzezroczysty: promień kończy się przy pierwszym trafieniu;
        # półprzezroczysty: po max_trafien (dalej prześwituje już prawie nic)
        if self.dysk.nieprzezroczystosc >= 1.0:
            stop[jh] = True
        else:
            stop[jh] = self.n_trafien[ih] >= self.dysk.max_trafien
        return stop

    def wyniki(self, ksztalt):
        h, w = ksztalt
        k = self.dysk.max_trafien
        return {
            "trafienia": self.trafienia.reshape(h, w, k, 3),
            "rzad": self.rzad.reshape(h, w, k),
            "n_trafien": self.n_trafien.reshape(h, w),
            "r1": self.r1.reshape(h, w),
        }


def przeciecie_prostej(x0, d, dysk):
    """Bez grawitacji: promień leci prosto, więc przecięcie z płaszczyzną liczymy wzorem.

    Zwraca (punkt przecięcia lub NaN, odległość t wzdłuż promienia lub inf)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -x0[:, 2] / d[:, 2]
    ok = np.isfinite(t) & (t > 0)
    p = np.where(ok[:, None], x0 + np.where(ok, t, 0)[:, None] * d, np.nan)
    rr = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
    ok &= (rr >= dysk.r_wew) & (rr <= dysk.r_zew)
    p[~ok] = np.nan
    return p, np.where(ok, t, np.inf)


# =============================================================================
# 2. Temperatura dysku
# =============================================================================

def _f_strumien(r, r_wew):
    """Strumień ciepła z dysku (Shakura–Sunyaev z zerowym naprężeniem na r_wew)."""
    x = r_wew / r
    return x ** 3 * (1.0 - np.sqrt(x))


def temperatura(r, dysk):
    """Temperatura [K] w odległości r. Zero poza dyskiem.

    Promieniowanie σT⁴ = strumień ciepła ~ (1/r³)·(1 − √(r_wew/r)):
      - daleko maleje jak 1/r³ (mniej energii grawitacyjnej do oddania),
      - przy samej krawędzi r_wew spada do zera (materia już nie krąży, tylko spada),
      - najgoręcej jest w r = 49/36·r_wew ≈ 1,36·r_wew.
    """
    r = np.asarray(r, dtype=float)
    f_max = _f_strumien(49.0 / 36.0 * dysk.r_wew, dysk.r_wew)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = dysk.t_max * np.clip(_f_strumien(r, dysk.r_wew) / f_max, 0, None) ** 0.25
    w_dysku = (r >= dysk.r_wew) & (r <= dysk.r_zew)
    return np.where(w_dysku, np.nan_to_num(t), 0.0)


# =============================================================================
# 3. Barwa ciała doskonale czarnego
# =============================================================================

def _gauss(lam, mu, s1, s2):
    s = np.where(lam < mu, s1, s2)
    return np.exp(-0.5 * ((lam - mu) / s) ** 2)


def krzywe_cie(lam):
    """Funkcje dopasowania barw CIE 1931 (przybliżenie Wymana, Sloana, Shirleya 2013)."""
    x = (1.056 * _gauss(lam, 599.8, 37.9, 31.0) + 0.362 * _gauss(lam, 442.0, 16.0, 26.7)
         - 0.065 * _gauss(lam, 501.1, 20.4, 26.2))
    y = 0.821 * _gauss(lam, 568.8, 46.9, 40.5) + 0.286 * _gauss(lam, 530.9, 16.3, 31.1)
    z = 1.217 * _gauss(lam, 437.0, 11.8, 36.0) + 0.681 * _gauss(lam, 459.0, 26.0, 13.8)
    return x, y, z


XYZ_DO_SRGB = np.array([[3.2406, -1.5372, -0.4986],
                        [-0.9689, 1.8758, 0.0415],
                        [0.0557, -0.2040, 1.0570]])


def _xyz_planck(T):
    """Barwa XYZ światła ciała o temperaturze T [K] (jednostki względne)."""
    lam = np.arange(360.0, 831.0, 5.0)                       # długości fali [nm]
    hc_k = 1.4388e7                                          # h·c/k_B [nm·K]
    T = np.atleast_1d(np.asarray(T, dtype=float))
    with np.errstate(over="ignore"):
        planck = 1.0 / (lam[None, :] ** 5 * np.expm1(hc_k / (lam[None, :] * T[:, None])))
    x, y, z = krzywe_cie(lam)
    return np.stack([planck @ x, planck @ y, planck @ z], axis=-1)


# tablica: liczenie całek dla każdego piksela byłoby wolne, więc liczymy raz i interpolujemy
_T_TABLICA = np.geomspace(500.0, 100_000.0, 600)
_RGB_TABLICA = _xyz_planck(_T_TABLICA) @ XYZ_DO_SRGB.T


def barwa_temperatury(T):
    """Liniowe RGB (sRGB, bez korekcji gamma) dla temperatur T. Wartości względne:
    jasność rośnie z temperaturą tak jak w rzeczywistości."""
    T = np.asarray(T, dtype=float)
    lt = np.log(np.clip(T, _T_TABLICA[0], _T_TABLICA[-1]))
    lt_tab = np.log(_T_TABLICA)
    rgb = np.stack([np.interp(lt, lt_tab, _RGB_TABLICA[:, c]) for c in range(3)], axis=-1)
    rgb = np.clip(rgb, 0, None)                               # barwy spoza zakresu ekranu
    rgb[T < _T_TABLICA[0]] = 0.0                              # za zimne, by świecić
    return rgb


def jasnosc_y(T):
    """Jasność (składowa Y) dla temperatur T, względna."""
    return _xyz_planck(T)[..., 1]


def na_ekran(rgb_lin, ekspozycja):
    """Jasność fizyczna -> wartość piksela 0–1 (jak aparat: ekspozycja + gamma)."""
    c = 1.0 - np.exp(-ekspozycja * np.clip(rgb_lin, 0, None))
    return c ** (1 / 2.2)


# =============================================================================
# 4. Efekty barwne: przesunięcie Dopplera i grawitacyjne
# =============================================================================

TRYBY_EFEKTOW = ("pelne", "grawitacyjne", "brak")


def lambda_z(x0, v0):
    """λ = L_z / E fotonu dla promieni o warunkach początkowych (x0, v0) z kamery.

    W naszym układzie pomocniczym moment pędu h = x × v jest stały, a |h| / v_∞ = b
    (parametr zderzenia). Śledzimy promień WSTECZ, więc prawdziwy foton leci w stronę
    przeciwną: λ = −h_z / v_∞.  λ jest stała wzdłuż całego toru.
    """
    x0 = np.asarray(x0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    h = np.cross(x0, v0)
    r0 = np.linalg.norm(x0, axis=-1)
    v_inf = np.sqrt(np.einsum("...i,...i", v0, v0) - np.einsum("...i,...i", h, h) / r0 ** 3)
    return -h[..., 2] / v_inf


def czynnik_g(r, lam, r_kam, efekty="pelne"):
    """g = ν_kamera / ν_dysk dla trafienia w odległości r, fotonu o λ = L_z/E,
    i kamery (nieruchomej) w odległości r_kam."""
    r = np.asarray(r, dtype=float)
    if efekty == "brak":
        return np.ones_like(r)
    kamera = np.sqrt(1.0 - fiz.R_S / r_kam)                  # √(1 − 2M/r_kam)
    if efekty == "grawitacyjne":                              # materia stoi w miejscu
        return np.sqrt(1.0 - fiz.R_S / r) / kamera
    if efekty == "pelne":                                     # materia krąży: + Doppler
        omega = np.sqrt(fiz.M / r ** 3)
        doppler = np.maximum(1.0 - omega * np.asarray(lam, dtype=float), 1e-6)
        return np.sqrt(1.0 - 3.0 * fiz.M / r) / (kamera * doppler)
    raise ValueError(f"nieznany tryb efektów: {efekty!r} (pelne, grawitacyjne, brak)")


# =============================================================================
# 5. Kolor piksela z trafień
# =============================================================================

def kolor_punktu(p, dysk, kamera_poz=None, g=None):
    """Kolor (0–1) punktów dysku p (…, 3). g – czynnik przesunięcia (None = brak efektów)."""
    r = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2)
    if dysk.wyglad == "temperatura":
        y_max = jasnosc_y(dysk.t_max)[0]
        t = temperatura(r, dysk)
        if g is not None:
            t = t * g                                        # T_obs = g · T
        return na_ekran(barwa_temperatury(t) / y_max, dysk.ekspozycja)
    if dysk.wyglad == "szachownica":
        return kolor_szachownicy(p, kamera_poz)
    raise ValueError(f"nieznany wygląd dysku: {dysk.wyglad!r} (temperatura, szachownica)")


def kolor_szachownicy(p, kamera_poz):
    """TRYB DIAGNOSTYCZNY: pierścienie co 1 r_s i wycinki co 30°.

    Pomarańczowe pola – przednia połowa dysku (bliżej kamery),
    niebieskie pola   – tylna połowa (za czarną dziurą).
    Dzięki temu widać, że łuk nad cieniem to TYLNA część dysku.
    """
    r = np.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2)
    phi = np.arctan2(p[..., 1], p[..., 0])
    jasne = (np.floor(r).astype(int) + np.floor(np.degrees(phi) / 30.0).astype(int)) % 2 == 0
    if kamera_poz is None:
        tyl = np.zeros(r.shape, dtype=bool)
    else:
        tyl = p[..., :2] @ np.asarray(kamera_poz)[:2] < 0
    przod_c = np.where(jasne[..., None], [0.98, 0.78, 0.62], [0.92, 0.41, 0.20])
    tyl_c = np.where(jasne[..., None], [0.70, 0.84, 0.98], [0.16, 0.47, 0.84])
    return np.where(tyl[..., None], tyl_c, przod_c)


def kolor_trafien(trafienia, n_trafien, dysk, kamera_poz=None, lam=None, r_kam=None):
    """Łączy trafienia jednego promienia w jeden kolor.

    Każde trafienie oddaje część α = nieprzezroczystość swojego koloru, a przepuszcza
    (1 − α) tego, co jest dalej. Zwraca (kolor dysku, ile tła prześwituje 0–1).
    lam, r_kam – λ = L_z/E każdego promienia i odległość kamery (do efektów barwnych);
                 bez nich efekty barwne są wyłączone.
    """
    a = dysk.nieprzezroczystosc
    kolor = np.zeros(trafienia.shape[:-2] + (3,))
    przepuszcza = np.ones(trafienia.shape[:-2])
    z_efektami = lam is not None and r_kam is not None and dysk.efekty != "brak"
    for k in range(trafienia.shape[-2]):
        jest = n_trafien > k
        if not np.any(jest):
            break
        p = trafienia[..., k, :][jest]
        g = None
        if z_efektami:
            r = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
            g = czynnik_g(r, np.broadcast_to(lam, n_trafien.shape)[jest], r_kam, dysk.efekty)
        c = kolor_punktu(p, dysk, kamera_poz, g)
        kolor[jest] += (przepuszcza[jest] * a)[:, None] * c
        przepuszcza[jest] *= (1.0 - a)
    return kolor, przepuszcza
