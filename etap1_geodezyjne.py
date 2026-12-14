"""Etap 1: tory promieni światła w 2D i testy liczbowe.

Uruchomienie (w katalogu projektu):
    python etap1_geodezyjne.py            # wykresy PNG + tabela testów -> wyniki/
    python etap1_geodezyjne.py --pokaz    # dodatkowo otwiera okna z wykresami
    python etap1_geodezyjne.py --k 0.02   # inny współczynnik kroku
"""

import argparse
import time
from pathlib import Path

import numpy as np

from bh import physics as fiz

WYNIKI = Path(__file__).resolve().parent / "wyniki"   # zawsze obok skryptu

# --- kolory (jasne tło, czytelne także dla osób z zaburzeniami widzenia barw) ---
TLO = "#fcfcfb"
TEKST = "#0b0b0b"
TEKST2 = "#52514e"
SIATKA = "#e4e3df"
SZARY = "#8a8984"
NIEBIESKI = "#2a78d6"   # promienie uciekające / teoria
POMARANCZ = "#eb6834"   # promienie pochłonięte / wyniki numeryczne
MORSKI = "#1baf7a"      # promienie prawie krytyczne


def ustaw_styl(plt):
    plt.rcParams.update({
        "figure.facecolor": TLO, "axes.facecolor": TLO, "savefig.facecolor": TLO,
        "axes.edgecolor": SZARY, "axes.labelcolor": TEKST, "axes.titlecolor": TEKST,
        "xtick.color": TEKST2, "ytick.color": TEKST2, "text.color": TEKST,
        "axes.grid": True, "grid.color": SIATKA, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 160,
    })


def zwykle_podzialki(os, wartosci):
    """Podziałki osi logarytmicznej jako zwykłe liczby z przecinkiem (np. 0,01)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    os.set_major_locator(FixedLocator(wartosci))
    os.set_minor_locator(NullLocator())
    os.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


RAMKA = dict(boxstyle="round,pad=0.25", fc=TLO, ec="none", alpha=0.9)


def rysuj_czarna_dziure(ax, etykiety=True):
    """Horyzont (czarne koło) i sfera fotonowa (przerywany okrąg)."""
    import matplotlib.patches as mp
    ax.add_patch(mp.Circle((0, 0), fiz.R_S, color=TEKST, zorder=5))
    ax.add_patch(mp.Circle((0, 0), fiz.R_FOTON, fill=False, ls="--", lw=1.0,
                           ec=TEKST2, zorder=5))
    if etykiety:
        ax.annotate("horyzont r = 1", (-0.5, -0.87), (-4.6, -3.15), fontsize=9,
                    color=TEKST, bbox=RAMKA, zorder=7,
                    arrowprops=dict(arrowstyle="-", color=TEKST, lw=0.8))
        ax.annotate("sfera fotonowa r = 1,5", (-1.06, 1.06), (-5.6, 3.25), fontsize=9,
                    color=TEKST, bbox=RAMKA, zorder=7,
                    arrowprops=dict(arrowstyle="-", color=TEKST, lw=0.8))


def rysuj_tory(ax, tory, status, kolory):
    """tory: tablica (kroki, N, 2)."""
    for i in range(tory.shape[1]):
        ax.plot(tory[:, i, 0], tory[:, i, 1], color=kolory[i], lw=1.1, zorder=3)


# =============================================================================
# Wykresy
# =============================================================================

def wykres_tory(plt, k):
    """Wiązka równoległych promieni z lewej strony."""
    b = np.concatenate([np.arange(0.5, 6.01, 0.5), -np.arange(0.5, 6.01, 0.5)])
    b_kryt = fiz.B_KR + np.array([1e-3, 1e-6])          # promienie okrążające
    b_wsz = np.concatenate([b, b_kryt])

    x0, v0 = fiz.promienie_rownolegle(b_wsz, x_start=-25.0)
    w = fiz.sledz(x0, v0, k=k, r_ucieczki=30.0, zapisz_tor=True)

    kolory = np.where(w["status"] == fiz.POCHLONIETY, POMARANCZ, NIEBIESKI).astype(object)
    kolory[len(b):] = MORSKI

    fig, ax = plt.subplots(figsize=(8, 6))
    rysuj_tory(ax, w["tory"], w["status"], kolory)
    rysuj_czarna_dziure(ax)
    ax.set_xlim(-10, 10)
    ax.set_ylim(-7.5, 7.5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$  [$r_s$]")
    ax.set_ylabel(r"$y$  [$r_s$]")
    ax.set_title("Tory promieni światła wokół czarnej dziury")

    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color=POMARANCZ, lw=2, label=r"pochłonięte ($b < b_\mathrm{kr} \approx 2{,}598$)"),
        Line2D([], [], color=NIEBIESKI, lw=2, label=r"ugięte, uciekają ($b > b_\mathrm{kr}$)"),
        Line2D([], [], color=MORSKI, lw=2, label=r"$b \approx b_\mathrm{kr}$: okrążają dziurę"),
    ], loc="upper left", fontsize=9, facecolor=TLO, framealpha=0.9, frameon=True,
        edgecolor=SIATKA)
    ax.text(-9.7, -7.2, "promienie nadlatują z lewej, równolegle;  b = odległość od osi",
            fontsize=8.5, color=TEKST2, bbox=RAMKA, zorder=7)
    fig.tight_layout()
    return fig


def wykres_kat_ugiecia(plt, k):
    b_gesto = fiz.B_KR * (1.0 + np.logspace(-3, np.log10(200 / fiz.B_KR - 1), 400))
    alfa_dokl = fiz.kat_ugiecia_dokladny(b_gesto)
    b_pkt = np.array([2.7, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200])
    alfa_num, b_pkt = fiz.kat_ugiecia_numeryczny(b_pkt, k=k)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.loglog(b_gesto, alfa_dokl, color=NIEBIESKI, lw=1.6, label="dokładna całka (teoria)")
    ax.loglog(b_gesto, fiz.kat_ugiecia_slabe_pole(b_gesto, rzad=1), color=SZARY,
              ls="--", lw=1.2, label="słabe pole: α ≈ 2/b")
    ax.loglog(b_pkt, alfa_num, "o", ms=6, color=POMARANCZ, mec=TLO, mew=1.2,
              label=f"RK4 (k = {k:g})".replace(".", ","), zorder=4)
    ax.axvline(fiz.B_KR, color=TEKST2, ls=":", lw=1.0)
    ax.text(fiz.B_KR * 1.04, 0.012, "$b_\\mathrm{kr} \\approx 2{,}598$\n(poniżej: wpada)",
            fontsize=8.5, color=TEKST2)
    zwykle_podzialki(ax.xaxis, [3, 5, 10, 20, 50, 100, 200])
    zwykle_podzialki(ax.yaxis, [0.01, 0.03, 0.1, 0.3, 1, 3])
    ax.set_xlabel(r"parametr zderzenia $b$  [$r_s$]")
    ax.set_ylabel(r"kąt ugięcia $\alpha$  [rad]")
    ax.set_title("Kąt ugięcia światła")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def wykres_zbieznosc(plt):
    kk = np.array([0.16, 0.08, 0.04, 0.02, 0.01, 0.005])
    bb = np.array([3.0, 5.0, 10.0])
    bledy = []
    for k in kk:
        alfa, b_dokl = fiz.kat_ugiecia_numeryczny(bb, k=k)
        bledy.append(np.abs(alfa - fiz.kat_ugiecia_dokladny(b_dokl)) / alfa)
    bledy = np.array(bledy)                                   # (len(kk), len(bb))
    rzedy = np.log2(bledy[:-1] / bledy[1:])

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for j, (b, kolor) in enumerate(zip(bb, [NIEBIESKI, POMARANCZ, MORSKI])):
        ax.loglog(kk, bledy[:, j], "o-", color=kolor, lw=1.4, ms=6, mec=TLO, mew=1.2,
                  label=f"b = {b:g}")
    ref = bledy[0, 0] * (kk / kk[0]) ** 4
    ax.loglog(kk, ref, ls="--", color=SZARY, lw=1.2, label="nachylenie 4 (~k⁴)")
    zwykle_podzialki(ax.xaxis, kk)
    ax.set_xlabel("współczynnik kroku k  (dt = k·r)")
    ax.set_ylabel("błąd względny kąta ugięcia")
    ax.set_title("Zbieżność RK4: krok 2× mniejszy → błąd ~16× mniejszy")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig, rzedy


def wykres_cien(plt, k):
    import matplotlib.patches as mp
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # lewy panel: wiązka promieni z kamery
    r_kam = 8.0
    psi_gr = fiz.promien_cienia_teoria(r_kam)
    psi = np.radians(np.arange(-48, 48.1, 4.0))
    psi = np.concatenate([psi, [psi_gr, -psi_gr]])
    x0, v0 = fiz.promienie_z_kamery(r_kam, psi)
    w = fiz.sledz(x0, v0, k=k, r_ucieczki=25.0, zapisz_tor=True)
    kolory = np.where(w["status"] == fiz.POCHLONIETY, POMARANCZ, NIEBIESKI).astype(object)
    kolory[-2:] = MORSKI
    rysuj_tory(ax1, w["tory"], w["status"], kolory)
    rysuj_czarna_dziure(ax1, etykiety=False)
    ax1.add_patch(mp.Polygon([[r_kam + 0.6, -0.35], [r_kam + 0.6, 0.35], [r_kam, 0]],
                             color=TEKST, zorder=6))
    ax1.text(r_kam + 0.1, 0.7, "kamera", fontsize=9, color=TEKST2)
    ax1.text(-6.6, -5.5, f"granica cienia: ψ = {np.degrees(psi_gr):.2f}°".replace(".", ","),
             fontsize=9, color=TEKST, bbox=RAMKA, zorder=7)
    ax1.set_xlim(-7, 10)
    ax1.set_ylim(-6, 6)
    ax1.set_aspect("equal")
    ax1.set_title("Promienie z kamery (r = 8)")
    ax1.set_xlabel(r"$x$  [$r_s$]")
    ax1.set_ylabel(r"$y$  [$r_s$]")

    # prawy panel: promień kątowy cienia w funkcji odległości kamery
    r_gesto = np.logspace(np.log10(2.0), np.log10(60.0), 300)
    r_pkt = np.array([3.0, 5.0, 10.0, 20.0, 50.0])
    psi_num = fiz.promien_cienia_numeryczny(r_pkt, k=k)
    ax2.loglog(r_gesto, np.degrees(fiz.promien_cienia_teoria(r_gesto)), color=NIEBIESKI,
               lw=1.6, label="teoria (OTW)")
    ax2.loglog(r_gesto, np.degrees(np.arcsin(1.0 / r_gesto)), color=SZARY, ls="--", lw=1.2,
               label="bez grawitacji (kula r = 1)")
    ax2.loglog(r_pkt, np.degrees(psi_num), "o", ms=6, color=POMARANCZ, mec=TLO, mew=1.2,
               label="RK4 + bisekcja", zorder=4)
    zwykle_podzialki(ax2.xaxis, [2, 3, 5, 10, 20, 30, 50])
    zwykle_podzialki(ax2.yaxis, [1, 2, 5, 10, 20, 50])
    ax2.set_xlabel(r"odległość kamery $r$  [$r_s$]")
    ax2.set_ylabel("promień kątowy cienia  [°]")
    ax2.set_title("Rozmiar cienia")
    ax2.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


# =============================================================================
# Testy liczbowe
# =============================================================================

def potega10(x, cyfry=1):
    """1.23e-09 -> ('1,2·10⁻⁹', '1{,}2\\cdot10^{-9}')."""
    if x == 0:
        return "0", "0"
    wyk = int(np.floor(np.log10(abs(x))))
    mant = f"{x / 10 ** wyk:.{cyfry}f}".replace(".", ",")
    gorne = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant}·10{str(wyk).translate(gorne)}", f"{mant.replace(',', '{,}')}\\cdot10^{{{wyk}}}"


def przecinek(x, f):
    s = f"{x:{f}}".replace(".", ",")
    return s, s.replace(",", "{,}")


def uruchom_testy(k, rzedy):
    wiersze = []  # (nazwa, nazwa LaTeX, wynik tekstowy, wynik LaTeX, czy OK)

    # 1. krytyczny parametr zderzenia
    b_num = fiz.b_krytyczne_numeryczne(k=k)
    e = abs(b_num - fiz.B_KR) / fiz.B_KR
    t, l = potega10(e)
    tb, lb = przecinek(b_num, ".10f")
    wiersze.append(("b_kr z bisekcji vs 3√3/2", r"$b_\mathrm{kr}$ z bisekcji vs $3\sqrt{3}/2$",
                    f"b = {tb}, błąd wzgl. {t}", f"$b={lb}$, błąd wzgl. ${l}$", e < 1e-8))

    # 2. kąt ugięcia vs dokładna kwadratura
    b = np.geomspace(3, 200, 25)
    alfa, b_dokl = fiz.kat_ugiecia_numeryczny(b, k=k)
    e = np.max(np.abs(alfa - fiz.kat_ugiecia_dokladny(b_dokl)) / alfa)
    t, l = potega10(e)
    wiersze.append(("kąt ugięcia RK4 vs całka, b ∈ [3, 200]",
                    r"kąt ugięcia RK4 vs całka, $b \in [3, 200]$",
                    f"maks. błąd wzgl. {t}", f"maks. błąd wzgl. ${l}$", e < 1e-7))

    # 3. słabe pole
    alfa, b_dokl = fiz.kat_ugiecia_numeryczny([1000.0], k=k)
    q = alfa[0] * b_dokl[0] / 2
    q2 = fiz.kat_ugiecia_slabe_pole(b_dokl[0], 2) * b_dokl[0] / 2
    q3 = fiz.kat_ugiecia_slabe_pole(b_dokl[0], 3) * b_dokl[0] / 2
    tq, lq = przecinek(q, ".7f")
    t2, l2 = przecinek(q2, ".7f")
    t3, l3 = przecinek(q3, ".7f")
    wiersze.append(("słabe pole, b = 1000: α·b/2", r"słabe pole, $b = 1000$: $\alpha b/2$",
                    f"{tq}  (wzór 2. rz.: {t2}, 3. rz.: {t3})",
                    f"${lq}$ (wzór 2.~rz.: ${l2}$, 3.~rz.: ${l3}$)", abs(q - q3) < 1e-7))

    # 4. rząd zbieżności (z wykresu zbieżności, pomijamy najgrubszy krok)
    r = rzedy[1:]
    t1, l1 = przecinek(r.min(), ".2f")
    t2, l2 = przecinek(r.max(), ".2f")
    wiersze.append(("rząd zbieżności (RK4: 4)", "rząd zbieżności (RK4: 4)",
                    f"{t1} – {t2}", f"${l1}$ -- ${l2}$",
                    np.all(np.abs(r - 4) < 0.25)))

    # 5. promień kątowy cienia
    r_kam = np.array([3.0, 5.0, 10.0, 20.0, 50.0])
    psi = fiz.promien_cienia_numeryczny(r_kam, k=k)
    e = np.max(np.abs(np.degrees(psi - fiz.promien_cienia_teoria(r_kam))))
    t, l = potega10(e)
    wiersze.append(("promień kątowy cienia, r_kam = 3…50",
                    r"promień kątowy cienia, $r_\mathrm{kam} = 3\ldots50$",
                    f"maks. różnica {t}°", f"maks. różnica ${l}$\\textdegree", e < 1e-6))

    # 6. zachowanie momentu pędu
    x0, v0 = fiz.promienie_rownolegle(np.geomspace(2.7, 100, 20), x_start=-1e3)
    w = fiz.sledz(x0, v0, k=k, r_ucieczki=1e3)
    e = np.max(np.abs(w["h"] - w["h0"]) / w["h0"])
    t, l = potega10(e)
    wiersze.append(("zachowanie momentu pędu h", r"zachowanie momentu pędu $h$",
                    f"maks. zmiana wzgl. {t}",
                    f"maks. zmiana wzgl. ${l}$", e < 1e-8))
    return wiersze


def zapisz_tabele(wiersze, k):
    szer = max(len(w[0]) for w in wiersze) + 2
    linie = [f"Etap 1 – testy liczbowe (k = {k:g})".replace(".", ","), ""]
    for nazwa, _, wynik, _, ok in wiersze:
        linie.append(f"{'OK ' if ok else 'BŁĄD'} {nazwa:<{szer}} {wynik}")
    tekst = "\n".join(linie)
    (WYNIKI / "testy_etap1.txt").write_text(tekst + "\n", encoding="utf-8")

    tex = [r"\begin{tabular}{@{}ll@{}}", r"\toprule",
           r"\textbf{Test} & \textbf{Wynik} \\", r"\midrule"]
    for _, nazwa_tex, _, wynik_tex, _ in wiersze:
        tex.append(f"{nazwa_tex} & {wynik_tex} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (WYNIKI / "testy_etap1.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return tekst


# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Etap 1: tory promieni w 2D i testy.")
    parser.add_argument("--k", type=float, default=0.01, help="współczynnik kroku dt = k·r")
    parser.add_argument("--pokaz", action="store_true", help="otwórz okna z wykresami")
    args = parser.parse_args()

    import matplotlib
    if not args.pokaz:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ustaw_styl(plt)
    WYNIKI.mkdir(exist_ok=True)

    start = time.perf_counter()
    print("Rysuję tory promieni...")
    wykres_tory(plt, args.k).savefig(WYNIKI / "tory_promieni.png")
    print("Liczę kąt ugięcia...")
    wykres_kat_ugiecia(plt, args.k).savefig(WYNIKI / "kat_ugiecia.png")
    print("Sprawdzam zbieżność...")
    fig, rzedy = wykres_zbieznosc(plt)
    fig.savefig(WYNIKI / "zbieznosc.png")
    print("Liczę rozmiar cienia...")
    wykres_cien(plt, args.k).savefig(WYNIKI / "cien.png")
    print("Testy liczbowe...\n")
    print(zapisz_tabele(uruchom_testy(args.k, rzedy), args.k))
    print(f"\nGotowe w {time.perf_counter() - start:.1f} s. Wyniki w katalogu {WYNIKI}")

    if args.pokaz:
        plt.show()


if __name__ == "__main__":
    main()
