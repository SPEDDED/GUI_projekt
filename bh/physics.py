"""Model fizyczny: promienie światła wokół nierotującej czarnej dziury (Schwarzschild).

Jednostki: G = c = 1, promień Schwarzschilda r_s = 1 (masa M = 1/2).
Ważne promienie:  horyzont r = 1,  sfera fotonowa r = 1,5,  ISCO r = 3.

Pomysł na całe obliczenie
-------------------------
Tor światła w metryce Schwarzschilda spełnia (u = 1/r, ' = d/dφ):

    u'' + u = (3/2) u²

Dokładnie ten sam kształt toru ma zwykła, newtonowska cząstka, na którą działa
siła centralna o wartości ~ 1/r⁴:

    a = -(3/2) h² x / |x|⁵,      h = |x × v|  (moment pędu, stały)

Dlatego zamiast równań ogólnej teorii względności całkujemy ten prosty układ
w zwykłych współrzędnych kartezjańskich. Kształt toru jest dokładny, a parametr t
wzdłuż toru jest tylko pomocniczy (to nie jest czas fizyczny).

Całkowanie: metoda Rungego-Kutty 4. rzędu (RK4) z krokiem dt = k·r
(duże kroki daleko od czarnej dziury, małe blisko niej).

Wszystkie funkcje liczą wiele promieni naraz: położenia i prędkości to tablice
o kształcie (N, 2) albo (N, 3).
"""

from functools import lru_cache

import numpy as np

# --- stałe ---------------------------------------------------------------------
R_S = 1.0                    # horyzont zdarzeń
M = 0.5                      # masa (G = c = 1)
R_FOTON = 1.5                # sfera fotonowa
R_ISCO = 3.0                 # najbardziej wewnętrzna stabilna orbita
B_KR = 1.5 * np.sqrt(3.0)    # krytyczny parametr zderzenia 3√3/2 ≈ 2,598

# --- statusy promieni ----------------------------------------------------------
LECI, POCHLONIETY, UCIEKL, LIMIT, W_DYSKU = 0, 1, 2, 3, 4


def _dot(a, b):
    """Iloczyn skalarny wiersz po wierszu."""
    return np.einsum("ij,ij->i", a, b)


# =============================================================================
# Równanie ruchu i całkowanie
# =============================================================================

def moment_pedu2(x, v):
    """Kwadrat momentu pędu h² = |x × v|²  (2D albo 3D).

    Liczony z iloczynu wektorowego, a nie ze wzoru |x|²|v|² − (x·v)²:
    dla promieni startujących z daleka ten drugi odejmuje dwie prawie równe,
    ogromne liczby i traci większość cyfr znaczących.
    """
    if x.shape[1] == 2:
        c = x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]
        return c * c
    c = np.cross(x, v)
    return _dot(c, c)


def przyspieszenie(x, h2):
    """Przyspieszenie a = −(3/2) h² x / r⁵."""
    r2 = _dot(x, x)
    r5 = r2 * r2 * np.sqrt(r2)
    return (-1.5 * h2 / r5)[:, None] * x


def krok_rk4(x, v, h2, dt):
    """Jeden krok RK4 dla układu x' = v, v' = a(x). dt: tablica (N,)."""
    dt = dt[:, None]
    a1 = przyspieszenie(x, h2)
    x2, v2 = x + 0.5 * dt * v, v + 0.5 * dt * a1
    a2 = przyspieszenie(x2, h2)
    x3, v3 = x + 0.5 * dt * v2, v + 0.5 * dt * a2
    a3 = przyspieszenie(x3, h2)
    x4, v4 = x + dt * v3, v + dt * a3
    a4 = przyspieszenie(x4, h2)
    x_nowe = x + dt / 6.0 * (v + 2.0 * v2 + 2.0 * v3 + v4)
    v_nowe = v + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)
    return x_nowe, v_nowe


def sledz(x0, v0, k=0.01, r_ucieczki=50.0, max_krokow=200_000,
          zapisz_tor=False, licz_obrot=False, postep=None, przy_kroku=None):
    """Śledzi promienie aż do pochłonięcia albo ucieczki.

    x0, v0      – położenia i kierunki początkowe, kształt (N, d)
    k           – współczynnik kroku: dt = k·r
    r_ucieczki  – promień uznawany za "nieskończoność" (liczba lub tablica (N,))
    zapisz_tor  – zapamiętaj położenia po każdym kroku (do wykresów)
    licz_obrot  – sumuj obrót kierunku lotu (tylko 2D) – to jest kąt ugięcia
    postep      – opcjonalna funkcja postep(ułamek_skończonych), wołana co 20 kroków
    przy_kroku  – opcjonalna funkcja przy_kroku(indeksy, x_przed, x_po) wołana po każdym
                  kroku (np. wykrywanie przecięć z dyskiem); zwraca maskę promieni,
                  które mają się zatrzymać (np. trafiły w nieprzezroczysty dysk) albo None

    Zakończenie promienia:
      pochłonięty: r < 1 (wpadł pod horyzont),
      uciekł:      r > r_ucieczki i promień się oddala (x·v > 0),
      w dysku:     przy_kroku kazał go zatrzymać.
    """
    x = np.array(x0, dtype=float, ndmin=2)
    v = np.array(v0, dtype=float, ndmin=2)
    n = len(x)
    h2 = moment_pedu2(x, v)
    r_ucieczki = np.broadcast_to(np.asarray(r_ucieczki, dtype=float), (n,))

    status = np.full(n, LECI)
    kroki = np.zeros(n, dtype=int)
    obrot = np.zeros(n)
    tory = [x.copy()] if zapisz_tor else None

    aktywne = np.arange(n)
    for nr_kroku in range(max_krokow):
        if aktywne.size == 0:
            break
        if postep is not None and nr_kroku % 20 == 0:
            postep(1.0 - aktywne.size / n)
        xa, va = x[aktywne], v[aktywne]
        dt = k * np.sqrt(_dot(xa, xa))
        xn, vn = krok_rk4(xa, va, h2[aktywne], dt)

        if licz_obrot:  # o ile obrócił się wektor prędkości w tym kroku
            wekt = va[:, 0] * vn[:, 1] - va[:, 1] * vn[:, 0]
            obrot[aktywne] += np.arctan2(wekt, _dot(va, vn))

        x[aktywne], v[aktywne] = xn, vn
        kroki[aktywne] += 1

        stop = np.zeros(len(aktywne), dtype=bool)
        if przy_kroku is not None:
            wynik_kroku = przy_kroku(aktywne, xa, xn)
            if wynik_kroku is not None:
                stop = wynik_kroku

        r = np.sqrt(_dot(xn, xn))
        pochl = (r < R_S) & ~stop
        uciekl = (r > r_ucieczki[aktywne]) & (_dot(xn, vn) > 0) & ~pochl & ~stop
        status[aktywne[pochl]] = POCHLONIETY
        status[aktywne[uciekl]] = UCIEKL
        status[aktywne[stop]] = W_DYSKU
        if zapisz_tor:
            tory.append(x.copy())
        aktywne = aktywne[~(pochl | uciekl | stop)]

    status[aktywne] = LIMIT
    return {
        "x": x, "v": v, "status": status, "kroki": kroki, "obrot": obrot,
        "h0": np.sqrt(h2),
        "h": np.sqrt(moment_pedu2(x, v)),
        "tory": np.array(tory) if zapisz_tor else None,
    }


# =============================================================================
# Warunki początkowe
# =============================================================================

def promienie_rownolegle(b, x_start=-1e6):
    """Promienie lecące z daleka w kierunku +x, przesunięte w bok o b."""
    b = np.atleast_1d(np.asarray(b, dtype=float))
    x0 = np.column_stack([np.full_like(b, x_start), b])
    v0 = np.column_stack([np.ones_like(b), np.zeros_like(b)])
    return x0, v0


def promienie_z_kamery(r_kam, psi):
    """Promienie wysyłane z nieruchomej kamery w punkcie (r_kam, 0).

    psi – kąt między promieniem a kierunkiem na czarną dziurę, mierzony
    przez obserwatora w jego lokalnym układzie. Składową radialną skracamy
    o √(1 − 1/r), dzięki czemu parametr zderzenia jest taki jak w OTW:
    b = r sin ψ / √(1 − 1/r).
    """
    r_kam, psi = np.broadcast_arrays(np.asarray(r_kam, float), np.asarray(psi, float))
    r_kam, psi = r_kam.ravel(), psi.ravel()
    x0 = np.column_stack([r_kam, np.zeros_like(r_kam)])
    v0 = np.column_stack([-np.sqrt(1.0 - 1.0 / r_kam) * np.cos(psi), np.sin(psi)])
    return x0, v0


def parametr_zderzenia(x, v):
    """b = h / v_∞ – stały wzdłuż toru.

    v_∞ wynika z zasady zachowania energii pomocniczego ruchu:
    v²/2 − h²/(2r³) = v_∞²/2.
    """
    x = np.array(x, float, ndmin=2)
    v = np.array(v, float, ndmin=2)
    h2 = moment_pedu2(x, v)
    r3 = _dot(x, x) ** 1.5
    return np.sqrt(h2 / (_dot(v, v) - h2 / r3))


# =============================================================================
# Wielkości z teorii (do testów)
# =============================================================================

def u_peryapsis(b):
    """Najmniejszy dodatni pierwiastek u³ − u² + 1/b² = 0, czyli 1/r_min (b > b_kr)."""
    b = np.asarray(b, dtype=float)
    c = 1.0 / b ** 2
    theta = np.arccos(np.clip(1.0 - 13.5 * c, -1.0, 1.0))
    u = 1.0 / 3.0 + (2.0 / 3.0) * np.cos(theta / 3.0 - 2.0 * np.pi / 3.0)
    for _ in range(3):  # dopracowanie metodą Newtona
        u = u - (u ** 3 - u ** 2 + c) / (3 * u ** 2 - 2 * u)
    return u


def kat_ugiecia_dokladny(b, n=200):
    """Kąt ugięcia α(b) z dokładnej całki (kwadratura Gaussa–Legendre'a).

    α = 2 ∫₀^{u0} du / √(1/b² − u² + u³) − π.
    Podstawienie u = u0(1 − s²) usuwa osobliwość na końcu przedziału.
    """
    b = np.atleast_1d(np.asarray(b, dtype=float))
    s, w = np.polynomial.legendre.leggauss(n)
    s, w = 0.5 * (s + 1.0), 0.5 * w                  # przedział [0, 1]
    u0 = u_peryapsis(b)[:, None]
    u = u0 * (1.0 - s ** 2)
    q = (u0 + u) - (u0 ** 2 + u0 * u + u ** 2)        # P(u) = (u0 − u)·q(u)
    calka = np.sum(w * 2.0 * np.sqrt(u0) / np.sqrt(q), axis=1)
    return 2.0 * calka - np.pi


def kat_ugiecia_slabe_pole(b, rzad=2):
    """Rozwinięcie dla dużych b: α = 2/b + 15π/(16 b²) + 16/(3 b³) + ..."""
    b = np.asarray(b, dtype=float)
    wyrazy = [2.0 / b, 15.0 * np.pi / (16.0 * b ** 2), 16.0 / (3.0 * b ** 3)]
    return sum(wyrazy[:rzad])


def promien_cienia_teoria(r_kam):
    """Promień kątowy cienia widziany przez nieruchomą kamerę: sin ψ = (b_kr/r)√(1 − 1/r)."""
    r_kam = np.asarray(r_kam, dtype=float)
    psi = np.arcsin(np.clip(B_KR / r_kam * np.sqrt(1.0 - 1.0 / r_kam), -1.0, 1.0))
    return np.where(r_kam >= R_FOTON, psi, np.pi - psi)


# =============================================================================
# Wielkości liczone numerycznie
# =============================================================================

def kat_ugiecia_numeryczny(b, k=0.01, odleglosc=1e6):
    """Kąt ugięcia z całkowania: promień leci z odległości `odleglosc` i tam wraca.

    Zwraca (alfa, b_dokladne). b_dokladne liczone z parametr_zderzenia,
    więc start z odległości skończonej nie wprowadza błędu.
    """
    x0, v0 = promienie_rownolegle(b, x_start=-odleglosc)
    wynik = sledz(x0, v0, k=k, r_ucieczki=odleglosc, licz_obrot=True)
    if np.any(wynik["status"] != UCIEKL):
        raise ValueError("część promieni nie uciekła – b musi być większe od b_kr")
    return np.abs(wynik["obrot"]), parametr_zderzenia(x0, v0)


def granica_wychwytu(dol, gora, zrob_promienie, k=0.01, n_siatka=65, rundy=8):
    """Szuka granicy między promieniami pochłoniętymi i uciekającymi.

    Bisekcja "na siatce": w każdej rundzie wysyłamy n_siatka promieni
    rozłożonych równo w [dol, gora], znajdujemy miejsce, gdzie pochłonięte
    przechodzą w uciekające, i zawężamy przedział (n_siatka − 1) razy.
    Można szukać kilku granic naraz (dol, gora – tablice).

    zrob_promienie(p) dostaje tablicę parametrów (m, n_siatka) i zwraca
    (x0, v0, r_ucieczki) dla wszystkich m·n_siatka promieni.
    Zakłada, że dla małych p promień jest pochłaniany, a dla dużych ucieka.
    """
    dol = np.atleast_1d(np.asarray(dol, dtype=float)).copy()
    gora = np.atleast_1d(np.asarray(gora, dtype=float)).copy()
    t = np.linspace(0.0, 1.0, n_siatka)
    for _ in range(rundy):
        p = dol[:, None] + (gora - dol)[:, None] * t[None, :]
        x0, v0, r_ucieczki = zrob_promienie(p)
        status = sledz(x0, v0, k=k, r_ucieczki=r_ucieczki)["status"]
        uciekl = (status == UCIEKL).reshape(p.shape)
        if not (np.all(~uciekl[:, 0]) and np.all(uciekl[:, -1])):
            raise ValueError("przedział nie obejmuje granicy wychwytu")
        j = np.argmax(uciekl, axis=1)          # pierwszy uciekający
        wiersze = np.arange(len(p))
        dol, gora = p[wiersze, j - 1], p[wiersze, j]
    return 0.5 * (dol + gora)


def b_krytyczne_numeryczne(k=0.01, odleglosc=1e3):
    """Krytyczny parametr zderzenia z bisekcji (promienie z daleka)."""
    def zrob(p):
        x0, v0 = promienie_rownolegle(p.ravel(), x_start=-odleglosc)
        return x0, v0, 50.0
    y_gran = granica_wychwytu(2.4, 2.8, zrob, k=k)[0]
    x0, v0 = promienie_rownolegle(y_gran, x_start=-odleglosc)
    return parametr_zderzenia(x0, v0)[0]


def promien_cienia_numeryczny(r_kam, k=0.01):
    """Promień kątowy cienia [rad] dla kamer w odległościach r_kam (r_kam > 1,5)."""
    r_kam = np.atleast_1d(np.asarray(r_kam, dtype=float))

    def zrob(p):
        r = np.repeat(r_kam, p.shape[1])
        x0, v0 = promienie_z_kamery(r, p.ravel())
        return x0, v0, np.maximum(2.0 * r, 50.0)

    return granica_wychwytu(np.zeros_like(r_kam), np.full_like(r_kam, np.pi / 2), zrob, k=k)


def kat_pierscienia_einsteina(r_kam, k=0.01, odleglosc=1e4, n_siatka=65, rundy=8):
    """Promień kątowy pierścienia Einsteina [rad] widziany z kamery w odległości r_kam.

    Pierścień Einsteina to obraz punktu nieba leżącego DOKŁADNIE za czarną dziurą.
    Szukamy kąta ψ, pod którym promień wypuszczony z kamery (w 2D, na osi +x)
    odlatuje dokładnie w kierunku −x, czyli tam, gdzie leży ten punkt nieba.
    Szukamy pierścienia zewnętrznego (najjaśniejszego), więc bierzemy największe
    takie ψ – bisekcją "na siatce", jak w granica_wychwytu.
    """
    def blad_kierunku(psi):
        x0, v0 = promienie_z_kamery(r_kam, psi)
        w = sledz(x0, v0, k=k, r_ucieczki=odleglosc, licz_obrot=True)
        kat0 = np.arctan2(v0[:, 1], v0[:, 0])
        f = kat0 + w["obrot"] - np.pi           # 0, gdy kierunek końcowy to dokładnie −x
        f[w["status"] != UCIEKL] = np.nan
        return f

    dol, gora = promien_cienia_teoria(r_kam) * 1.001, np.pi / 2
    t = np.linspace(0.0, 1.0, n_siatka)
    for _ in range(rundy):
        psi = dol + (gora - dol) * t
        f = blad_kierunku(psi)
        zm = np.where(np.isfinite(f[:-1]) & np.isfinite(f[1:]) & (np.sign(f[:-1]) != np.sign(f[1:])))[0]
        if len(zm) == 0:
            raise ValueError("nie znaleziono pierścienia Einsteina")
        j = zm[-1]                                # zewnętrzny pierścień
        dol, gora = psi[j], psi[j + 1]
    return 0.5 * (dol + gora)


@lru_cache(maxsize=8)
def _wezly_gaussa(n):
    """Węzły i wagi kwadratury Gaussa–Legendre'a na przedziale [0, 1] (liczone raz)."""
    s, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (s + 1.0), 0.5 * w


def _kat_do_peryapsis(a, u0, n=200):
    """∫ od u = a do u0 z du / √P(u), czyli o jaki kąt obróci się promień
    od odległości 1/a do najbliższego punktu toru (peryapsis). Gauss–Legendre.

    Podstawienie u = u0 − (u0 − a)·s² usuwa osobliwość w u0 (jak w kat_ugiecia_dokladny).
    """
    s, w = _wezly_gaussa(n)
    u = u0 - (u0 - a) * s ** 2
    q = (u0 + u) - (u0 ** 2 + u0 * u + u ** 2)          # P(u) = (u0 − u)·q(u)
    return 2.0 * np.sqrt(u0 - a) * np.sum(w / np.sqrt(q))


def promien_na_plaszczyznie(r_kam, psi, kat=np.pi / 2):
    """Dokładna odległość od środka, w której promień z kamery przecina płaszczyznę
    obróconą o `kat` od kierunku kamery (dla kat = 90°: płaszczyznę dysku widzianego
    z góry, gdy kamera stoi nad biegunem). Liczone całką z równania toru, bez RK4.

    Promień najpierw zbliża się do dziury (u = 1/r rośnie do u0), potem oddala.
    Kąt, o jaki się obrócił, to całka dφ = du / √(1/b² − u² + u³).
    Zwraca NaN, gdy promień wpada do dziury albo nie dolatuje do płaszczyzny.
    """
    b = r_kam * np.sin(psi) / np.sqrt(1.0 - 1.0 / r_kam)
    if b <= B_KR * (1 + 1e-9):
        return np.nan
    u0 = float(u_peryapsis(b))
    u_c = 1.0 / r_kam
    phi_kam = _kat_do_peryapsis(u_c, u0)
    if phi_kam >= kat:                          # przecina, zanim dotrze do peryapsis
        cel, lo, hi = phi_kam - kat, u_c, u0
    else:                                       # przecina, gdy już się oddala
        cel, lo, hi = kat - phi_kam, 0.0, u0
        if _kat_do_peryapsis(0.0, u0) < cel:
            return np.nan
    for _ in range(80):                         # _kat_do_peryapsis(u) maleje z u
        sr = 0.5 * (lo + hi)
        if _kat_do_peryapsis(sr, u0) > cel:
            lo = sr
        else:
            hi = sr
    return 1.0 / (0.5 * (lo + hi))


def kat_dla_promienia_dysku(r_kam, R, kat=np.pi / 2):
    """Odwrotność promien_na_plaszczyznie: pod jakim kątem ψ od środka obrazu
    widać okrąg o promieniu R leżący na płaszczyźnie (bisekcja)."""
    lo = promien_cienia_teoria(r_kam) * (1 + 1e-6)
    hi = np.radians(89.0)
    for _ in range(60):
        sr = 0.5 * (lo + hi)
        rr = promien_na_plaszczyznie(r_kam, sr, kat)
        if np.isnan(rr) or rr < R:
            lo = sr
        else:
            hi = sr
    return 0.5 * (lo + hi)
