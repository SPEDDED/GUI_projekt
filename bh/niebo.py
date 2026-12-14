"""Tło nieba: jaki kolor ma kierunek, w którym promień odleciał do "nieskończoności".

Niebo traktujemy jak tapetę naklejoną od środka na ogromną kulę (jak kopuła planetarium).
Kierunek lotu promienia zamieniamy na dwie liczby – "długość i szerokość geograficzną"
nieba – i odczytujemy kolor tapety w tym miejscu.

Środek tapety (u = 0,5, v = 0,5) leży w kierunku −x, czyli dokładnie ZA czarną dziurą,
gdy kamera stoi na osi +x. Szew tapety (u = 0 = 1) jest za plecami kamery.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

# --- kolory siatki kontrolnej ------------------------------------------------------
# półkula "za dziurą" (x < 0): cztery ćwiartki w czterech kolorach,
# półkula "za kamerą" (x > 0): szara.
KOLORY_CWIARTEK = {          # (prawo = +y, góra = +z) patrząc z kamery na osi +x
    (+1, +1): (0.92, 0.41, 0.20),   # prawa górna   – pomarańczowa
    (-1, +1): (0.16, 0.47, 0.84),   # lewa górna    – niebieska
    (-1, -1): (0.11, 0.69, 0.48),   # lewa dolna    – zielona
    (+1, -1): (0.55, 0.36, 0.78),   # prawa dolna   – fioletowa
}
KOLOR_TYLU = (0.55, 0.55, 0.55)
KOLOR_TLA_GWIAZD = np.array([0.006, 0.008, 0.016])


def wspolrzedne_nieba(d):
    """Kierunek (…, 3) -> (u, v) w [0, 1]: u – "długość", v – "szerokość" nieba."""
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    u = 0.5 + np.arctan2(-d[..., 1], -d[..., 0]) / (2 * np.pi)
    v = 0.5 - np.arcsin(np.clip(d[..., 2], -1, 1)) / np.pi
    return u, v


def kierunek_z_uv(u, v):
    """Odwrotność wspolrzedne_nieba: (u, v) -> jednostkowy kierunek."""
    lon = (np.asarray(u, dtype=float) - 0.5) * 2 * np.pi
    lat = (0.5 - np.asarray(v, dtype=float)) * np.pi
    return np.stack([-np.cos(lat) * np.cos(lon), -np.cos(lat) * np.sin(lon), np.sin(lat)],
                    axis=-1)


# =============================================================================
# 1. Siatka kontrolna – liczona wzorem, bez tekstury
# =============================================================================

def niebo_siatka(d, krok_deg=10.0):
    """Szachownica o polach krok_deg × krok_deg stopni.

    Po co: na szachownicy od razu widać, jak grawitacja wygina obraz – proste linie
    stają się łukami, a pola przy cieniu są ściśnięte lub rozciągnięte.
    Kolory ćwiartek pokazują, z której części nieba przyszło światło
    (np. czy obraz jest odwrócony).
    """
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    u, v = wspolrzedne_nieba(d)
    i = np.floor(u * 360.0 / krok_deg).astype(int)
    j = np.floor(v * 180.0 / krok_deg).astype(int)
    jasne = (i + j) % 2 == 0

    kolor = np.empty(d.shape[:-1] + (3,))
    tyl = d[..., 0] > 0
    kolor[tyl] = KOLOR_TYLU
    for (sy, sz), c in KOLORY_CWIARTEK.items():
        m = ~tyl & (np.sign(d[..., 1]) == sy) & (np.sign(d[..., 2]) == sz)
        kolor[m] = c
    kolor[d[..., 1] == 0] = KOLOR_TYLU    # zerowy kierunek y (praktycznie się nie zdarza)
    # jasne pola: kolor rozjaśniony do bieli w 75%
    kolor = np.where(jasne[..., None], 0.25 * kolor + 0.75, kolor)
    return kolor


# =============================================================================
# 1b. Koło barw – tło bez ostrych krawędzi, symetryczne wokół osi kamera–dziura
# =============================================================================

def niebo_kolo_barw(d, os=(-1.0, 0.0, 0.0), biel_deg=25.0):
    """Tło, którego kolor zmienia się płynnie.

    - odcień (barwa) zależy od kąta DOOKOŁA osi kamera–dziura: w prawo czerwony,
      w górę żółto-zielony, w lewo turkusowy, w dół fioletowy (pełne koło barw),
    - nasycenie: dokładnie za dziurą biel, pełny kolor od biel_deg stopni dalej,
    - jasność: maleje od punktu za dziurą (jasno) do punktu za kamerą (ciemno).

    W przeciwieństwie do siatki nie ma tu żadnego wyróżnionego kierunku ani ostrych
    granic, więc widać, że sama czarna dziura nie dzieli obrazu na ćwiartki.
    os – kierunek "dokładnie za dziurą" (dla kamery na osi +x to −x).
    """
    from matplotlib.colors import hsv_to_rgb
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    a = np.asarray(os, dtype=float)
    a = a / np.linalg.norm(a)
    e1 = np.cross(a, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.cross(a, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)                       # "w prawo" na obrazie
    e2 = np.cross(e1, a)                           # "w górę" na obrazie
    delta = np.arccos(np.clip(d @ a, -1, 1))       # odległość kątowa od punktu za dziurą
    phi = np.arctan2(d @ e2, d @ e1)               # kąt dookoła osi
    t = np.clip(delta / np.radians(biel_deg), 0, 1)
    nasycenie = t * t * (3 - 2 * t)                # płynne przejście od bieli do koloru
    jasnosc = 1.0 - 0.7 * delta / np.pi
    hsv = np.stack([(phi / (2 * np.pi)) % 1.0, 0.85 * nasycenie, jasnosc], axis=-1)
    return hsv_to_rgb(hsv)


# =============================================================================
# 2. Tekstura (gwiazdy albo zdjęcie panoramiczne)
# =============================================================================

def probkuj(tekstura, d):
    """Kolor tekstury równoprostokątnej (wys, szer, 3) w kierunkach d – interpolacja dwuliniowa."""
    h, w = tekstura.shape[:2]
    u, v = wspolrzedne_nieba(d)
    x = u * w - 0.5
    y = np.clip(v * h - 0.5, 0, h - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0 %= w
    x1 = (x0 + 1) % w                        # zawijanie w poziomie (szew tapety)
    y1 = np.minimum(y0 + 1, h - 1)
    return ((1 - fx) * (1 - fy) * tekstura[y0, x0] + fx * (1 - fy) * tekstura[y0, x1]
            + (1 - fx) * fy * tekstura[y1, x0] + fx * fy * tekstura[y1, x1])


@lru_cache(maxsize=2)
def tekstura_gwiazd(szer=4096, n_gwiazd=14000, seed=7):
    """Proceduralne (losowe, ale powtarzalne) niebo z gwiazdami i pasem Drogi Mlecznej."""
    rng = np.random.default_rng(seed)
    wys = szer // 2
    tex = np.zeros((wys, szer, 3)) + KOLOR_TLA_GWIAZD

    # kierunki pikseli tekstury
    vv, uu = np.meshgrid((np.arange(wys) + 0.5) / wys, (np.arange(szer) + 0.5) / szer,
                         indexing="ij")
    d = kierunek_z_uv(uu, vv)

    # pas Drogi Mlecznej: jasność zależy od odległości od nachylonego "równika"
    normalna = np.array([0.35, -0.55, 0.76])
    normalna /= np.linalg.norm(normalna)
    odl = d @ normalna
    szum = _gladki_szum(rng, wys, szer)
    pas = np.exp(-(odl / 0.16) ** 2) * (0.35 + 0.65 * szum)
    tex += pas[..., None] * np.array([0.22, 0.19, 0.16])

    # gwiazdy: równomiernie na kuli + dodatkowe w pasie
    z = rng.uniform(-1, 1, n_gwiazd)
    phi = rng.uniform(-np.pi, np.pi, n_gwiazd)
    jasnosc = 0.25 + 1.75 * rng.random(n_gwiazd) ** 6           # większość słabych
    temp = rng.random(n_gwiazd)                                 # 0 – czerwonawa, 1 – niebieskawa
    barwa = np.column_stack([1.0 - 0.25 * temp, 0.9 + 0.05 * temp, 0.75 + 0.25 * temp])
    x = (0.5 + phi / (2 * np.pi)) * szer          # położenie gwiazdy w pikselach tekstury
    y = (0.5 - np.arcsin(z) / np.pi) * wys
    for dx in (-1, 0, 1):                          # mała rozmyta "plamka" 3×3 px
        for dy in (-1, 0, 1):
            xi = np.floor(x).astype(int) + dx
            yi = np.floor(y).astype(int) + dy
            waga = np.exp(-((xi + 0.5 - x) ** 2 + (yi + 0.5 - y) ** 2) / 0.35)
            ok = (yi >= 0) & (yi < wys)
            np.add.at(tex, (yi[ok], xi[ok] % szer), (jasnosc * waga)[ok, None] * barwa[ok])
    return np.clip(tex, 0, 1)


def _gladki_szum(rng, wys, szer, komorki=(12, 24)):
    """Gładki szum: losowa siatka 12×24 powiększona interpolacją."""
    g = rng.random((komorki[0] + 1, komorki[1] + 1))
    y = np.linspace(0, komorki[0], wys)
    x = np.linspace(0, komorki[1], szer)
    y0, x0 = np.floor(y).astype(int).clip(0, komorki[0] - 1), np.floor(x).astype(int).clip(0, komorki[1] - 1)
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, e = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    return (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * e)


def wczytaj_panorame(sciezka):
    """Zdjęcie panoramiczne 2:1 (np. z ESA/NASA) jako tekstura nieba, wartości 0–1."""
    from PIL import Image
    img = Image.open(Path(sciezka)).convert("RGB")
    return np.asarray(img, dtype=float) / 255.0
