"""Etap 2: pierwszy obraz czarnej dziury (CPU) i testy liczbowe.

Uruchomienie (w katalogu etapu):
    python etap2_obraz.py              # obrazy PNG + tabela testów -> wyniki/
    python etap2_obraz.py --szybko     # mniejsza rozdzielczość (ok. 4× szybciej)

Pojedynczy obraz z własnymi ustawieniami: python render.py --help
"""

import argparse
import time
from pathlib import Path

import numpy as np

from bh import physics as fiz
from bh import render as R
from bh.kamera import Kamera, promienie_kamery

WYNIKI = Path(__file__).resolve().parent / "wyniki"   # zawsze obok skryptu

TLO = "#fcfcfb"
TEKST = "#0b0b0b"
TEKST2 = "#52514e"


def kamera_glowna(szybko=False):
    """Kamera z prezentacji: r = 20, na "równiku", pole widzenia 70°."""
    return Kamera(r=20.0, inklinacja=0.0, azymut=0.0, fov=70.0,
                  szer=320 if szybko else 640, wys=180 if szybko else 360)


# =============================================================================
# Obrazy
# =============================================================================

def porownanie(plt, kam, obraz_g, obraz_0):
    """Obok siebie: z grawitacją i bez, z zaznaczonym rozmiarem cienia z teorii."""
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
    cx, cy = kam.szer / 2 - 0.5, kam.wys / 2 - 0.5
    for ax, obraz, tytul, r_teoria, opis in [
        (axs[0], obraz_0, "Bez grawitacji: zwykła czarna kula r = 1",
         R.promien_cienia_teoria_px(kam, grawitacja=False), "kula r = 1"),
        (axs[1], obraz_g, "Z grawitacją: cień czarnej dziury",
         R.promien_cienia_teoria_px(kam), "cień z teorii"),
    ]:
        ax.imshow(obraz, interpolation="nearest")
        okrag = plt.Circle((cx, cy), r_teoria, fill=False, ls="--", lw=1.2, ec="#ff2d2d")
        ax.add_patch(okrag)
        ax.set_title(tytul, fontsize=11, fontweight="bold", color=TEKST)
        ax.text(6, kam.wys - 8, f"czerwony okrąg: {opis}, promień {r_teoria:.1f} px".replace(".", ","),
                fontsize=8.5, color=TEKST, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
        ax.axis("off")
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


def mapa_krokow(plt, kam, wynik):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    im = ax.imshow(wynik["kroki"], cmap="Blues", interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("liczba kroków RK4 na piksel", color=TEKST2)
    ax.set_title("Ile pracy kosztuje każdy piksel", fontsize=11, fontweight="bold", color=TEKST)
    ax.text(6, kam.wys - 8, f"średnio {wynik['kroki'].mean():.0f} kroków, najwięcej "
            f"{wynik['kroki'].max()} (promienie okrążające dziurę)",
            fontsize=8.5, color=TEKST, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.axis("off")
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


# =============================================================================
# Testy liczbowe
# =============================================================================

def przecinek(x, f):
    s = f"{x:{f}}".replace(".", ",")
    return s, s.replace(",", "{,}")


def potega10(x, cyfry=1):
    if x == 0:
        return "0", "0"
    wyk = int(np.floor(np.log10(abs(x))))
    mant = f"{x / 10 ** wyk:.{cyfry}f}".replace(".", ",")
    gorne = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant}·10{str(wyk).translate(gorne)}", f"{mant.replace(',', '{,}')}\\cdot10^{{{wyk}}}"


def zmierz_cien(kam, grawitacja=True):
    w = R.sledz_piksele(kam, grawitacja=grawitacja)
    return R.promien_cienia_px(w), R.promien_cienia_teoria_px(kam, grawitacja), w


def uruchom_testy(wynik_glowny, kam):
    """Zwraca listę (nazwa, nazwa LaTeX, wynik, wynik LaTeX, ok)."""
    wiersze = []

    # 1. cień na obrazie z prezentacji
    zm, teo = R.promien_cienia_px(wynik_glowny), R.promien_cienia_teoria_px(kam)
    t1, l1 = przecinek(zm, ".2f")
    t2, l2 = przecinek(teo, ".2f")
    t3, l3 = przecinek(abs(zm - teo), ".2f")
    wiersze.append(("promień cienia, kamera r = 20", r"promień cienia, kamera $r = 20$",
                    f"{t1} px (teoria {t2} px, różnica {t3} px)",
                    f"${l1}$ px (teoria ${l2}$ px, różnica ${l3}$ px)", abs(zm - teo) < 0.5))

    # 2. cień z kamery pochylonej i obróconej (sprawdza osie kamery)
    kam2 = Kamera(r=8.0, inklinacja=35.0, azymut=120.0, fov=70.0, szer=300, wys=300)
    zm, teo, _ = zmierz_cien(kam2)
    t3, l3 = przecinek(abs(zm - teo), ".2f")
    wiersze.append(("promień cienia, kamera r = 8 pochylona 35°",
                    r"promień cienia, kamera $r = 8$ pochylona $35^\circ$",
                    f"różnica {t3} px", f"różnica ${l3}$ px", abs(zm - teo) < 0.5))

    # 3. bez grawitacji: kula r = 1 (sprawdza samą kamerę, bez fizyki)
    zm, teo, _ = zmierz_cien(kam, grawitacja=False)
    t3, l3 = przecinek(abs(zm - teo), ".2f")
    wiersze.append(("bez grawitacji: kula r = 1", r"bez grawitacji: kula $r = 1$",
                    f"różnica {t3} px", f"różnica ${l3}$ px", abs(zm - teo) < 0.5))

    # 4. okrągłość cienia
    o = R.okraglosc_cienia(wynik_glowny)
    t, l = przecinek(o, ".4f")
    wiersze.append(("okrągłość cienia (koło = 1)", "okrągłość cienia (koło = 1)",
                    f"stosunek osi {t}", f"stosunek osi ${l}$", abs(o - 1) < 0.01))

    # 5. pierścień Einsteina: 2D (etap 1) vs 3D (kamera i renderer etapu 2)
    psi_e = fiz.kat_pierscienia_einsteina(kam.r)
    kam3 = Kamera(r=kam.r, inklinacja=25.0, azymut=40.0)
    przod, prawo, gora = kam3.osie()
    beta = np.radians(np.arange(0, 360, 30))          # 12 punktów dookoła pierścienia
    n = (np.cos(psi_e) * przod[None, :] + np.sin(psi_e)
         * (np.cos(beta)[:, None] * prawo + np.sin(beta)[:, None] * gora))
    x0, v0 = promienie_kamery(kam3, n)
    w = fiz.sledz(x0, v0, k=R.K_RENDER, r_ucieczki=1e4)
    v_kon = w["v"] / np.linalg.norm(w["v"], axis=1, keepdims=True)
    za_dziura = -kam3.pozycja() / kam3.r
    blad = np.max(np.arccos(np.clip(v_kon @ za_dziura, -1, 1)))
    tp, lp = przecinek(np.degrees(psi_e), ".3f")
    tb, lb = potega10(np.degrees(blad))
    wiersze.append(("pierścień Einsteina: 3D vs 2D",
                    "pierścień Einsteina: 3D vs 2D",
                    f"ψ = {tp}°, odchyłka {tb}°",
                    f"$\\psi = {lp}^\\circ$, odchyłka ${lb}^\\circ$", np.degrees(blad) < 1e-4))

    # 6. symetria obrotowa: 36 kierunków dookoła środka obrazu, wewnątrz i na zewnątrz pierścienia
    rozrzuty, obroty = [], []
    for psi in (10.0, 30.0):
        rozrzut, _, obrot, _ = R.symetria_obrotowa(kam, psi)
        rozrzuty.append(rozrzut)
        obroty.append(obrot)
    tr, lr = potega10(max(rozrzuty))
    wiersze.append(("symetria obrotowa (36 kierunków co 10°)",
                    r"symetria obrotowa (36 kierunków co $10^\circ$)",
                    f"rozrzut {tr}°, obraz obrócony o {obroty[0]:.0f}° / {obroty[1]:.0f}°",
                    f"rozrzut ${lr}^\\circ$, obraz obrócony o ${obroty[0]:.0f}^\\circ$ / "
                    f"${obroty[1]:.0f}^\\circ$",
                    max(rozrzuty) < 1e-6 and abs(obroty[0] - 180) < 1e-6 and abs(obroty[1]) < 1e-6))
    return wiersze


def zapisz_tabele(wiersze, kam, czas, kroki_sr):
    szer = max(len(w[0]) for w in wiersze) + 2
    linie = ["Etap 2 – testy liczbowe", ""]
    for nazwa, _, wynik, _, ok in wiersze:
        linie.append(f"{'OK ' if ok else 'BŁĄD'} {nazwa:<{szer}} {wynik}")
    linie += ["", f"Czas renderu {kam.szer}×{kam.wys} ({kam.szer * kam.wys} promieni): "
                  f"{czas:.1f} s, średnio {kroki_sr:.0f} kroków RK4 na piksel".replace(".", ",", 1)]
    tekst = "\n".join(linie)
    (WYNIKI / "testy_etap2.txt").write_text(tekst + "\n", encoding="utf-8")

    tex = [r"\begin{tabular}{@{}ll@{}}", r"\toprule",
           r"\textbf{Test} & \textbf{Wynik} \\", r"\midrule"]
    for _, nazwa_tex, _, wynik_tex, _ in wiersze:
        tex.append(f"{nazwa_tex} & {wynik_tex} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (WYNIKI / "testy_etap2.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return tekst


# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Etap 2: pierwszy obraz czarnej dziury.")
    parser.add_argument("--szybko", action="store_true", help="obrazy 320×180 zamiast 640×360")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    WYNIKI.mkdir(exist_ok=True)
    start = time.perf_counter()

    kam = kamera_glowna(args.szybko)
    print(f"Renderuję {kam.szer}×{kam.wys} = {kam.szer * kam.wys} promieni (CPU)...")
    wynik = R.sledz_piksele(kam, postep=R.pasek_postepu("z grawitacją"))
    print(f"\r  z grawitacją: gotowe w {wynik['czas']:.1f} s" + " " * 20)
    wynik_0 = R.sledz_piksele(kam, grawitacja=False)

    print("Koloruję niebo i zapisuję obrazy...")
    obraz_siatka = R.koloruj(wynik, "siatka")
    obraz_siatka_0 = R.koloruj(wynik_0, "siatka")
    R.zapisz_png(obraz_siatka, WYNIKI / "obraz_siatka.png")
    R.zapisz_png(obraz_siatka_0, WYNIKI / "obraz_bez_grawitacji.png")
    R.zapisz_png(R.koloruj(wynik, "gwiazdy"), WYNIKI / "obraz_gwiazdy.png")
    porownanie(plt, kam, obraz_siatka, obraz_siatka_0).savefig(WYNIKI / "porownanie.png", dpi=150)
    obraz_kolo = R.koloruj(wynik, "kolo")
    obraz_kolo_0 = R.koloruj(wynik_0, "kolo")
    R.zapisz_png(obraz_kolo, WYNIKI / "obraz_kolo_barw.png")
    porownanie(plt, kam, obraz_kolo, obraz_kolo_0).savefig(WYNIKI / "porownanie_kolo_barw.png",
                                                            dpi=150)
    mapa_krokow(plt, kam, wynik).savefig(WYNIKI / "mapa_krokow.png", dpi=150)

    print("Testy liczbowe...\n")
    wiersze = uruchom_testy(wynik, kam)
    print(zapisz_tabele(wiersze, kam, wynik["czas"], wynik["kroki"].mean()))
    print(f"\nGotowe w {time.perf_counter() - start:.1f} s. Wyniki w katalogu {WYNIKI}")


if __name__ == "__main__":
    main()
