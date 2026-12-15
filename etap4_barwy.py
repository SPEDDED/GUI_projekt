"""Etap 4: efekty barwne (Doppler + grawitacyjne przesunięcie ku czerwieni) i renderer GPU.

Uruchomienie (w katalogu etapu):
    python etap4_barwy.py              # obrazy PNG + tabela testów -> wyniki/
    python etap4_barwy.py --szybko     # mniejsza rozdzielczość

Podgląd na żywo: python app.py
"""

import argparse
import time
from pathlib import Path

import numpy as np

from bh import physics as fiz
from bh import render as R
from bh.dysk import czynnik_g, lambda_z
from bh.kamera import Kamera, promienie_kamery
from bh.scena import Scena

WYNIKI = Path(__file__).resolve().parent / "wyniki"   # zawsze obok skryptu

TLO = "#fcfcfb"
TEKST = "#0b0b0b"
TEKST2 = "#52514e"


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


def mapa_g(wynik, r_kam):
    """g dla każdego piksela, który trafił w dysk (NaN gdzie indziej)."""
    traf = wynik["n_trafien"] > 0
    p = wynik["trafienia"][..., 0, :]
    r = np.hypot(p[..., 0], p[..., 1])
    return np.where(traf, czynnik_g(np.where(traf, r, 10.0), wynik["lambda_z"], r_kam), np.nan)


# =============================================================================
# Obrazy
# =============================================================================

def trzy_obrazy(plt, obrazy, tytuly):
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.4))
    for ax, obraz, tytul in zip(axs, obrazy, tytuly):
        ax.imshow(obraz, interpolation="nearest")
        ax.set_title(tytul, fontsize=11, fontweight="bold", color=TEKST)
        ax.axis("off")
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


def wykres_mapy_g(plt, g):
    from matplotlib.colors import TwoSlopeNorm
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.set_facecolor("#1a1a19")
    norm = TwoSlopeNorm(vmin=np.nanmin(g), vcenter=1.0, vmax=np.nanmax(g))
    im = ax.imshow(g, cmap="RdBu", norm=norm, interpolation="nearest")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("g = ν w kamerze / ν w dysku", color=TEKST2)
    ax.set_title("Przesunięcie częstotliwości światła z dysku", fontsize=11, fontweight="bold",
                 color=TEKST)
    h = g.shape[0]
    ax.text(6, h - 8, "niebieski: g > 1 (materia leci do nas), czerwony: g < 1 (ucieka / grawitacja)",
            fontsize=8.5, color=TEKST, bbox=dict(fc="white", ec="none", alpha=0.85, pad=2))
    ax.set_xticks([])
    ax.set_yticks([])
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


def gpu_vs_cpu(plt, obraz_c, obraz_g):
    roznica = np.abs(obraz_g - obraz_c).max(axis=-1)
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.4))
    for ax, obraz, tytul in [(axs[0], obraz_c, "CPU (NumPy, wzorzec)"),
                             (axs[1], obraz_g, "GPU (shader GLSL)")]:
        ax.imshow(obraz, interpolation="nearest")
        ax.set_title(tytul, fontsize=11, fontweight="bold", color=TEKST)
        ax.axis("off")
    axs[2].imshow(np.clip(roznica * 20, 0, 1), cmap="gray", interpolation="nearest")
    axs[2].set_title("Różnica × 20", fontsize=11, fontweight="bold", color=TEKST)
    axs[2].axis("off")
    fig.patch.set_facecolor(TLO)
    fig.tight_layout()
    return fig


# =============================================================================
# Testy liczbowe
# =============================================================================

def uruchom_testy(wynik, kam, gpu_dane):
    wiersze = []

    # 1. widok z góry: każdy foton dolatujący do osi ma L_z = 0
    kg = Kamera(r=20.0, inklinacja=90.0, szer=60, wys=60)
    lam = lambda_z(*promienie_kamery(kg))
    t, l = potega10(max(np.max(np.abs(lam)), 1e-300))
    wiersze.append(("widok z góry: brak Dopplera (λ = L_z/E = 0)",
                    r"widok z góry: brak Dopplera ($\lambda = L_z/E = 0$)",
                    f"maks. |λ| = {t}", f"maks. $|\\lambda| = {l}$", np.max(np.abs(lam)) < 1e-9))

    # 2. λ stałe wzdłuż toru
    kz = Kamera(r=25.0, inklinacja=8.0, azymut=30.0, szer=24, wys=14)
    x0, v0 = promienie_kamery(kz)
    w = fiz.sledz(x0, v0, k=R.K_RENDER, r_ucieczki=200.0)
    ok = w["status"] == fiz.UCIEKL
    rozn = np.max(np.abs(lambda_z(w["x"][ok], w["v"][ok]) - lambda_z(x0, v0)[ok]))
    t, l = potega10(rozn)
    wiersze.append(("λ stałe wzdłuż toru (koniec vs start)",
                    r"$\lambda$ stałe wzdłuż toru (koniec vs start)",
                    f"maks. różnica {t}", f"maks. różnica ${l}$", rozn < 1e-8))

    # 3. granica szczególnej teorii względności
    r = 1e4
    v = np.sqrt(fiz.M / r)
    stw = np.sqrt(1 - v ** 2) / (1 - v) * np.sqrt(1 - 2 * fiz.M / r)
    rozn = abs(czynnik_g(r, r, 1e12, "pelne") / stw - 1)
    t, l = potega10(max(rozn, 1e-300))
    wiersze.append(("daleko od dziury: wzór = Doppler ze STW",
                    "daleko od dziury: wzór = Doppler ze STW",
                    f"różnica względna {t}", f"różnica względna ${l}$", rozn < 1e-7))

    # 4. strona zbliżająca się
    g = mapa_g(wynik, kam.r)
    pol = g.shape[1] // 2
    lewa, prawa = np.nanmean(g[:, :pol]), np.nanmean(g[:, pol:])
    t1, l1 = przecinek(lewa, ".2f")
    t2, l2 = przecinek(prawa, ".2f")
    t3, l3 = przecinek(np.nanmin(g), ".2f")
    t4, l4 = przecinek(np.nanmax(g), ".2f")
    wiersze.append(("lewa strona leci do nas (g > 1), prawa ucieka",
                    "lewa strona leci do nas ($g > 1$), prawa ucieka",
                    f"średnie g: {t1} / {t2}, zakres {t3}–{t4}",
                    f"średnie $g$: ${l1}$ / ${l2}$, zakres ${l3}$--${l4}$", lewa > 1.0 > prawa))

    # 5–6. GPU
    if gpu_dane is None:
        wiersze.append(("GPU vs CPU", "GPU vs CPU", "pominięty – brak OpenGL 3.3",
                        "pominięty -- brak OpenGL 3.3", True))
    else:
        status_ok, srednia, r_px, r_teo = gpu_dane
        t1, l1 = przecinek(100 * status_ok, ".2f")
        t2, l2 = przecinek(srednia, ".4f")
        wiersze.append(("GPU vs CPU: te same piksele i kolory",
                        "GPU vs CPU: te same piksele i kolory",
                        f"zgodny status {t1}%, średnia |Δ| {t2}",
                        f"zgodny status ${l1}\\%$, średnia $|\\Delta|$ ${l2}$",
                        status_ok > 0.995 and srednia < 0.01))
        t3, l3 = przecinek(abs(r_px - r_teo), ".2f")
        wiersze.append(("GPU: promień cienia vs teoria", "GPU: promień cienia vs teoria",
                        f"różnica {t3} px", f"różnica ${l3}$ px", abs(r_px - r_teo) < 0.5))
    return wiersze


def zapisz_tabele(wiersze, czasy):
    szer = max(len(w[0]) for w in wiersze) + 2
    linie = ["Etap 4 – testy liczbowe", ""]
    for nazwa, _, wynik, _, ok in wiersze:
        linie.append(f"{'OK ' if ok else 'BŁĄD'} {nazwa:<{szer}} {wynik}")
    linie += ["", czasy]
    tekst = "\n".join(linie)
    (WYNIKI / "testy_etap4.txt").write_text(tekst + "\n", encoding="utf-8")
    tex = [r"\begin{tabular}{@{}ll@{}}", r"\toprule",
           r"\textbf{Test} & \textbf{Wynik} \\", r"\midrule"]
    for _, nazwa_tex, _, wynik_tex, _ in wiersze:
        tex.append(f"{nazwa_tex} & {wynik_tex} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (WYNIKI / "testy_etap4.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    return tekst


# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Etap 4: efekty barwne i GPU.")
    parser.add_argument("--szybko", action="store_true", help="obrazy 320×180 zamiast 640×360")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    WYNIKI.mkdir(exist_ok=True)
    start = time.perf_counter()
    szer, wys = (320, 180) if args.szybko else (640, 360)

    scena = Scena()                                   # realistyczna, efekty pełne
    kam = scena.kamera(szer, wys)
    print(f"Renderuję {szer}×{wys} na CPU (wzorzec)...")
    obraz, wynik = R.renderuj_scene(scena, szer, wys, postep=R.pasek_postepu("CPU"))
    czas_cpu = wynik["czas"]
    print(f"\r  CPU: gotowe w {czas_cpu:.1f} s" + " " * 30)

    print("Koloruję warianty efektów...")
    obrazy = [R.koloruj(wynik, "gwiazdy", scena.zmien(efekty=e).obiekt_dysku())
              for e in ("brak", "grawitacyjne", "pelne")]
    R.zapisz_png(obraz, WYNIKI / "obraz_barwy.png")
    trzy_obrazy(plt, obrazy, ["Bez efektów barwnych", "Tylko przesunięcie grawitacyjne",
                              "Pełne: Doppler + grawitacja"]).savefig(
        WYNIKI / "porownanie_efektow.png", dpi=150)
    wykres_mapy_g(plt, mapa_g(wynik, kam.r)).savefig(WYNIKI / "mapa_g.png", dpi=150)

    gpu_dane, czasy = None, f"CPU {szer}×{wys}: {czas_cpu:.1f} s".replace(".", ",")
    try:
        from bh.gpu import RendererGPU, utworz_kontekst
        gpu = RendererGPU(utworz_kontekst())
        karta = gpu.ctx.info.get("GL_RENDERER", "?")
        print(f"Renderuję na GPU ({karta})...")
        obraz_g, status_g, _ = gpu.renderuj(scena, szer, wys)
        _, _, czas_gpu = gpu.renderuj(scena, szer, wys)           # 2. raz: bez kompilacji
        gpu_vs_cpu(plt, obraz, obraz_g).savefig(WYNIKI / "gpu_vs_cpu.png", dpi=150)
        sc = Scena(dysk=False, r=20.0, inklinacja=30.0, azymut=70.0,
                   fov=float(np.degrees(4 * fiz.promien_cienia_teoria(20.0))))
        _, st, _ = gpu.renderuj(sc, 200, 200)
        r_px = np.sqrt(np.count_nonzero(st == fiz.POCHLONIETY) / np.pi)
        gpu_dane = (np.mean(status_g == wynik["status"]), np.abs(obraz_g - obraz).mean(),
                    r_px, R.promien_cienia_teoria_px(sc.kamera(200, 200)))
        czasy += (f", GPU {szer}×{wys}: {czas_gpu * 1000:.0f} ms "
                  f"(≈{czas_cpu / czas_gpu:.0f}× szybciej, karta: {karta})")
    except Exception as e:
        print(f"  GPU niedostępne ({e}) – pomijam porównanie.")

    print("Testy liczbowe...\n")
    print(zapisz_tabele(uruchom_testy(wynik, kam, gpu_dane), czasy))
    print(f"\nGotowe w {time.perf_counter() - start:.1f} s. Wyniki w katalogu {WYNIKI}")


if __name__ == "__main__":
    main()
