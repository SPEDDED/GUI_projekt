"""Etap 3: dysk akrecyjny – obrazy i testy liczbowe.

Uruchomienie (w katalogu etapu):
    python etap3_dysk.py              # obrazy PNG + tabela testów -> wyniki/
    python etap3_dysk.py --szybko     # mniejsza rozdzielczość (ok. 4× szybciej)

Pojedynczy obraz z własnymi ustawieniami: python render.py --help
"""

import argparse
import time
from pathlib import Path

import numpy as np

from bh import physics as fiz
from bh import render as R
from bh.dysk import (Dysk, Rejestrator, barwa_temperatury, jasnosc_y, na_ekran,
                     temperatura)
from bh.kamera import Kamera, promienie_kamery

WYNIKI = Path(__file__).resolve().parent / "wyniki"   # zawsze obok skryptu

TLO = "#fcfcfb"
TEKST = "#0b0b0b"
TEKST2 = "#52514e"
SIATKA = "#e4e3df"
POMARANCZ = "#eb6834"


def kamera_glowna(szybko=False):
    """Kamera z prezentacji: r = 25, 8° nad płaszczyzną dysku, pole widzenia 60°."""
    return Kamera(r=25.0, inklinacja=8.0, azymut=0.0, fov=60.0,
                  szer=320 if szybko else 640, wys=180 if szybko else 360)


def kamera_z_gory(szybko=False):
    """Kamera nad biegunem – dysk widziany z góry (do testu krawędzi)."""
    n = 150 if szybko else 300
    return Kamera(r=20.0, inklinacja=90.0, fov=90.0, szer=n, wys=n)


# =============================================================================
# Obrazy
# =============================================================================

def dwa_obrazy(plt, lewy, prawy, tytul_l, tytul_p):
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.75))
    for ax, obraz, tytul in [(axs[0], lewy, tytul_l), (axs[1], prawy, tytul_p)]:
        ax.imshow(obraz, interpolation="nearest")
        ax.set_title(tytul, fontsize=11, fontweight="bold", color=TEKST)
        ax.axis("off")
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


def jeden_obraz(plt, obraz, tytul, podpis=None):
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.imshow(obraz, interpolation="nearest")
    ax.set_title(tytul, fontsize=11, fontweight="bold", color=TEKST)
    if podpis:
        h = obraz.shape[0]
        ax.text(6, h - 8, podpis, fontsize=8.5, color=TEKST,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.axis("off")
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


def wykres_temperatury(plt, dysk):
    """Profil temperatury T(r) i pasek z barwą dysku w danej odległości."""
    r = np.linspace(dysk.r_wew, dysk.r_zew, 600)
    t = temperatura(r, dysk)
    y_max = jasnosc_y(dysk.t_max)[0]
    pasek = na_ekran(barwa_temperatury(t) / y_max, dysk.ekspozycja)

    fig, (ax, axp) = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True,
                                  gridspec_kw={"height_ratios": [4, 0.6], "hspace": 0.08})
    ax.plot(r, t, color=POMARANCZ, lw=1.8)
    r_max = 49 / 36 * dysk.r_wew
    ax.axvline(r_max, color=TEKST2, ls=":", lw=1)
    ax.annotate(f"najgoręcej: r = {r_max:.2f}, T = {dysk.t_max:.0f} K".replace(".", ","),
                (r_max, dysk.t_max), (r_max + 1.0, dysk.t_max * 0.97), fontsize=9, color=TEKST,
                arrowprops=dict(arrowstyle="-", color=TEKST2, lw=0.8))
    ax.annotate("krawędź wewnętrzna (ISCO):\nmateria już nie krąży, T = 0",
                (dysk.r_wew, 0), (dysk.r_wew + 0.6, dysk.t_max * 0.25), fontsize=9, color=TEKST,
                arrowprops=dict(arrowstyle="-", color=TEKST2, lw=0.8))
    ax.set_ylabel("temperatura T [K]", color=TEKST)
    ax.set_title("Temperatura dysku w zależności od odległości", fontsize=11,
                 fontweight="bold", color=TEKST)
    ax.set_facecolor(TLO)
    ax.grid(color=SIATKA, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_ylim(0, dysk.t_max * 1.12)
    axp.imshow(pasek[None, :, :], aspect="auto", extent=(r[0], r[-1], 0, 1))
    axp.set_yticks([])
    axp.set_xlabel(r"odległość od środka $r$  [$r_s$]   (pasek: barwa dysku w tej odległości)",
                   color=TEKST)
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


def promienie_w_kierunku(kam, psi_deg, beta_deg):
    """Promienie pod kątami psi od środka obrazu, w kierunkach beta (0° = w prawo, 90° = w górę)."""
    przod, prawo, gora = kam.osie()
    psi, beta = np.radians(psi_deg), np.radians(beta_deg)
    n = (np.cos(psi)[:, None] * przod
         + np.sin(psi)[:, None] * (np.cos(beta)[:, None] * prawo + np.sin(beta)[:, None] * gora))
    return promienie_kamery(kam, n)


def uruchom_testy(wynik_glowny, wynik_z_gory, kam, kam_g, dysk):
    """Zwraca listę (nazwa, nazwa LaTeX, wynik, wynik LaTeX, ok)."""
    wiersze = []

    # 1–2. krawędzie dysku widzianego z góry: obraz vs dokładna całka
    for opis, rr in [("wewnętrzna", dysk.r_wew), ("zewnętrzna", dysk.r_zew)]:
        zm = R.promien_okregu_na_dysku_px(wynik_z_gory, rr)
        teo = R.promien_okregu_na_dysku_teoria_px(kam_g, rr)
        t1, l1 = przecinek(zm, ".2f")
        t2, l2 = przecinek(teo, ".2f")
        t3, l3 = przecinek(abs(zm - teo), ".2f")
        wiersze.append((f"krawędź {opis} dysku (r = {rr:g}), widok z góry",
                        f"krawędź {opis} dysku ($r = {rr:g}$), widok z góry",
                        f"{t1} px (teoria {t2} px, różnica {t3} px)",
                        f"${l1}$ px (teoria ${l2}$ px, różnica ${l3}$ px)", abs(zm - teo) < 0.5))

    # 3. punkt przecięcia (RK4 + interpolacja) vs dokładna całka
    rng = np.random.default_rng(5)
    psi = rng.uniform(9.0, 40.0, 60)
    beta = rng.uniform(0.0, 360.0, 60)
    x0, v0 = promienie_w_kierunku(kam_g, psi, beta)
    rej = Rejestrator(len(x0), Dysk(r_wew=0.0, r_zew=1e9))
    fiz.sledz(x0, v0, k=R.K_RENDER, r_ucieczki=200.0, przy_kroku=rej)
    teo = np.array([fiz.promien_na_plaszczyznie(kam_g.r, np.radians(p)) for p in psi])
    blad = np.nanmax(np.abs(rej.r1 - teo))
    tb, lb = potega10(blad)
    wiersze.append(("punkt trafienia w dysk: RK4 vs całka", "punkt trafienia w dysk: RK4 vs całka",
                    f"maks. błąd {tb} r_s (60 promieni)",
                    f"maks. błąd ${lb}\\,r_s$ (60 promieni)", blad < 1e-3))

    # 4. łuk nad cieniem to tylna połowa dysku, łuk pod cieniem – jej spód
    psh = np.degrees(fiz.promien_cienia_teoria(kam.r))
    wyniki_luk = []
    for beta_deg in (90.0, -90.0):
        psis = np.arange(psh + 0.2, psh + 15.0, 0.2)
        x0, v0 = promienie_w_kierunku(kam, psis, np.full_like(psis, beta_deg))
        rej = Rejestrator(len(x0), dysk)
        fiz.sledz(x0, v0, k=R.K_RENDER, r_ucieczki=200.0, przy_kroku=rej)
        traf = rej.n_trafien > 0
        if beta_deg < 0:                       # pod cieniem: tylko łuk z 2. przecięcia
            traf &= rej.rzad[:, 0] == 2
        tyl = (rej.trafienia[:, 0, :] @ kam.pozycja()) < 0
        wyniki_luk.append((np.count_nonzero(traf & tyl), np.count_nonzero(traf)))
    (a1, n1), (a2, n2) = wyniki_luk
    wiersze.append(("łuki nad i pod cieniem = tylna połowa dysku",
                    "łuki nad i pod cieniem = tylna połowa dysku",
                    f"nad: {a1}/{n1} promieni, pod: {a2}/{n2}",
                    f"nad: {a1}/{n1} promieni, pod: {a2}/{n2}",
                    n1 > 0 and n2 > 0 and a1 == n1 and a2 == n2))

    # 5. profil temperatury
    r = np.linspace(dysk.r_wew, dysk.r_zew, 200001)
    t = temperatura(r, dysk)
    r_max = r[np.argmax(t)]
    t1, l1 = przecinek(r_max, ".3f")
    t2, l2 = przecinek(49 / 36 * dysk.r_wew, ".3f")
    wiersze.append(("najgorętsze miejsce dysku (teoria 49/36·r_wew)",
                    r"najgorętsze miejsce dysku (teoria $\frac{49}{36}r_\mathrm{wew}$)",
                    f"r = {t1} (teoria {t2}), T(r_wew) = {t[0]:.0f} K",
                    f"$r = {l1}$ (teoria ${l2}$), $T(r_\\mathrm{{wew}}) = {t[0]:.0f}$ K",
                    abs(r_max - 49 / 36 * dysk.r_wew) < 1e-3 and t[0] == 0))

    # 6. barwy ciała doskonale czarnego
    c3, c65, c15 = (barwa_temperatury(T) for T in (3000.0, 6500.0, 15000.0))
    c65n = c65 / c65.max()
    biel = 1 - c65n.min()
    tb, lb = przecinek(100 * biel, ".1f")
    ok = (c3[0] > c3[1] > c3[2]) and (c15[2] > c15[0]) and biel < 0.1
    wiersze.append(("barwy: 3000 K pomarańcz, 6500 K biel, 15 000 K błękit",
                    "barwy: 3000 K pomarańcz, 6500 K biel, 15\\,000 K błękit",
                    f"6500 K: kanały różnią się o {tb}%", f"6500 K: kanały różnią się o ${lb}\\%$", ok))

    # 7. bez Dopplera obraz dysku jest symetryczny lewo–prawo
    r1 = wynik_glowny["r1"]
    lustro = r1[:, ::-1]
    oba = np.isfinite(r1) & np.isfinite(lustro)
    rozn = np.max(np.abs(r1[oba] - lustro[oba]))
    zgodne = np.array_equal(np.isfinite(r1), np.isfinite(lustro))
    tr, lr = potega10(rozn)
    wiersze.append(("symetria lewo–prawo (bez efektu Dopplera)",
                    "symetria lewo--prawo (bez efektu Dopplera)",
                    f"różnica {tr} r_s", f"różnica ${lr}\\,r_s$", zgodne and rozn < 1e-6))
    return wiersze


def zapisz_tabele(wiersze, kam, czas, kroki_sr):
    szer = max(len(w[0]) for w in wiersze) + 2
    linie = ["Etap 3 – testy liczbowe", ""]
    for nazwa, _, wynik, _, ok in wiersze:
        linie.append(f"{'OK ' if ok else 'BŁĄD'} {nazwa:<{szer}} {wynik}")
    linie += ["", f"Czas renderu {kam.szer}×{kam.wys} ({kam.szer * kam.wys} promieni): "
                  f"{czas:.1f} s, średnio {kroki_sr:.0f} kroków RK4 na piksel".replace(".", ",", 1)]
    tekst = "\n".join(linie)
    (WYNIKI / "testy_etap3.txt").write_text(tekst + "\n", encoding="utf-8")

    tex = [r"\begin{tabular}{@{}ll@{}}", r"\toprule",
           r"\textbf{Test} & \textbf{Wynik} \\", r"\midrule"]
    for _, nazwa_tex, _, wynik_tex, _ in wiersze:
        tex.append(f"{nazwa_tex} & {wynik_tex} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (WYNIKI / "testy_etap3.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return tekst


# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Etap 3: dysk akrecyjny.")
    parser.add_argument("--szybko", action="store_true", help="obrazy 320×180 zamiast 640×360")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    WYNIKI.mkdir(exist_ok=True)
    start = time.perf_counter()

    dysk = Dysk(efekty="brak", ekspozycja=1.5)        # jak w etapie 3: bez efektów barwnych
    dysk_diag = Dysk(wyglad="szachownica")            # TRYB DIAGNOSTYCZNY
    kam = kamera_glowna(args.szybko)

    print(f"Renderuję {kam.szer}×{kam.wys} = {kam.szer * kam.wys} promieni (CPU)...")
    wynik = R.sledz_piksele(kam, dysk=dysk, postep=R.pasek_postepu("z grawitacją"))
    print(f"\r  z grawitacją: gotowe w {wynik['czas']:.1f} s" + " " * 20)
    wynik_0 = R.sledz_piksele(kam, grawitacja=False, dysk=dysk)
    kam_g = kamera_z_gory(args.szybko)
    wynik_g = R.sledz_piksele(kam_g, dysk=dysk, postep=R.pasek_postepu("widok z góry"))
    print(f"\r  widok z góry: gotowe w {wynik_g['czas']:.1f} s" + " " * 20)

    print("Koloruję i zapisuję obrazy...")
    obraz = R.koloruj(wynik, "gwiazdy", dysk)
    obraz_0 = R.koloruj(wynik_0, "gwiazdy", dysk)
    R.zapisz_png(obraz, WYNIKI / "obraz_dysk.png")
    R.zapisz_png(R.koloruj(wynik_g, "gwiazdy", dysk), WYNIKI / "dysk_z_gory.png")
    dwa_obrazy(plt, obraz_0, obraz, "Bez grawitacji: płaski dysk i kula r = 1",
               "Z grawitacją: dysk zakrzywiony wokół cienia").savefig(
        WYNIKI / "porownanie_dysk.png", dpi=150)
    jeden_obraz(plt, R.koloruj(wynik, "kolo", dysk_diag), "Tryb diagnostyczny",
                "pomarańczowe pola: przód dysku, niebieskie: tył (za czarną dziurą)").savefig(
        WYNIKI / "dysk_diagnostyka.png", dpi=150)
    wykres_temperatury(plt, dysk).savefig(WYNIKI / "profil_temperatury.png", dpi=150)

    print("Testy liczbowe...\n")
    wiersze = uruchom_testy(wynik, wynik_g, kam, kam_g, dysk)
    print(zapisz_tabele(wiersze, kam, wynik["czas"], wynik["kroki"].mean()))
    print(f"\nGotowe w {time.perf_counter() - start:.1f} s. Wyniki w katalogu {WYNIKI}")


if __name__ == "__main__":
    main()
