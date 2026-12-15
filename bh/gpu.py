"""Renderer GPU: ten sam ray tracing co w bh/render.py, ale w shaderze GLSL (OpenGL 3.3).

Karta graficzna ma setki/tysiące małych rdzeni, więc liczy tysiące pikseli naraz.
Każdy piksel to niezależny promień, więc ray tracing idealnie się do tego nadaje:
na CPU (NumPy) obraz 640×360 liczy się kilkanaście sekund, na GPU – ułamek sekundy.

Jak to działa:
  1. Rysujemy prostokąt na cały ekran (bh/shadery/ekran.vert).
  2. Dla każdego piksela karta uruchamia program bh/shadery/promienie.frag,
     który śledzi promień (RK4, dysk, efekty barwne, niebo) i zwraca kolor.
  3. Tablice potrzebne w shaderze wysyłamy jako tekstury:
       - niebo z gwiazdami (ta sama tekstura co na CPU),
       - barwa ciała doskonale czarnego dla różnych temperatur (LUT – "tablica podglądu").
  4. Duże obrazy liczymy kafelkami (np. 256×256), żeby jedno wywołanie nie trwało zbyt
     długo – Windows resetuje sterownik karty, gdy jedno polecenie trwa dłużej niż ok. 2 s.

Renderer CPU zostaje wersją wzorcową: tests/test_etap4_gpu.py porównuje oba obrazy.
"""

import time
from pathlib import Path

import moderngl
import numpy as np

from .dysk import _RGB_TABLICA, _T_TABLICA, jasnosc_y
from .niebo import tekstura_gwiazd

SHADERY = Path(__file__).resolve().parent / "shadery"
TRYB_EFEKTOW = {"brak": 0, "grawitacyjne": 1, "pelne": 2}
TRYB_NIEBA = {"gwiazdy": 0, "kolo": 1, "siatka": 2}
TRYB_WYGLADU = {"temperatura": 0, "szachownica": 1}


def utworz_kontekst():
    """Kontekst OpenGL bez okna (do testów i zapisu do pliku).

    Na Windowsie/macOS i Linuksie z ekranem wystarcza domyślny; na Linuksie bez ekranu
    (np. serwer) próbujemy jeszcze EGL.
    """
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception:
        return moderngl.create_standalone_context(require=330, backend="egl")


class RendererGPU:
    def __init__(self, ctx):
        self.ctx = ctx
        vert = (SHADERY / "ekran.vert").read_text(encoding="utf-8")
        self.prog = ctx.program(vertex_shader=vert,
                                fragment_shader=(SHADERY / "promienie.frag").read_text(encoding="utf-8"))
        self.prog_wysw = ctx.program(vertex_shader=vert,
                                     fragment_shader=(SHADERY / "wyswietl.frag").read_text(encoding="utf-8"))
        prostokat = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.vbo = ctx.buffer(prostokat.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f", "in_pos")])
        self.vao_wysw = ctx.vertex_array(self.prog_wysw, [(self.vbo, "2f", "in_pos")])

        # tablica barw ciała doskonale czarnego (ta sama co na CPU)
        lut = np.ascontiguousarray(_RGB_TABLICA, dtype="f4")
        self.lut = ctx.texture((len(lut), 1), 3, lut.tobytes(), dtype="f4")
        self.lut.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.lut.repeat_x = self.lut.repeat_y = False

        # niebo z gwiazdami (ta sama tekstura co na CPU, połówkowa precyzja)
        tex = np.ascontiguousarray(tekstura_gwiazd(), dtype="f2")
        wys, szer = tex.shape[:2]
        self.gwiazdy = ctx.texture((szer, wys), 3, tex.tobytes(), dtype="f2")
        self.gwiazdy.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.gwiazdy.repeat_x = True                  # szew tapety: zawijanie w poziomie
        self.gwiazdy.repeat_y = False

        self._fbo = {}                                # bufory obrazu wg rozmiaru

    # -------------------------------------------------------------------------------
    def _ustaw(self, nazwa, wartosc):
        try:
            self.prog[nazwa].value = wartosc
        except KeyError:                              # kompilator usunął nieużywany uniform
            pass

    def ustaw_scene(self, scena, szer, wys):
        kam = scena.kamera(szer, wys)
        przod, prawo, gora = kam.osie()
        u = self._ustaw
        u("u_res", (float(szer), float(wys)))
        u("u_pos", tuple(map(float, kam.pozycja())))
        u("u_przod", tuple(map(float, przod)))
        u("u_prawo", tuple(map(float, prawo)))
        u("u_gora", tuple(map(float, gora)))
        u("u_f", float(kam.ogniskowa_px()))
        u("u_rkam", float(scena.r))
        u("u_grawitacja", int(scena.grawitacja))
        u("u_k", float(scena.k))
        u("u_max_krokow", int(scena.max_krokow))
        u("u_r_ucieczki", float(max(200.0, 4.0 * scena.r)))
        u("u_dysk", int(scena.dysk))
        u("u_r_wew", float(scena.r_wew))
        u("u_r_zew", float(scena.r_zew))
        u("u_t_max", float(scena.t_max))
        u("u_alfa", float(scena.nieprzezroczystosc))
        u("u_ekspozycja", float(scena.ekspozycja))
        u("u_y_max_inv", float(1.0 / jasnosc_y(scena.t_max)[0]))
        u("u_wyglad", TRYB_WYGLADU[scena.wyglad])
        u("u_efekty", TRYB_EFEKTOW[scena.efekty])
        u("u_max_trafien", 4)
        u("u_niebo", TRYB_NIEBA[scena.niebo])
        u("u_lut_ln_t", (float(np.log(_T_TABLICA[0])), float(np.log(_T_TABLICA[-1]))))
        u("u_lut_n", float(len(_T_TABLICA)))
        self.gwiazdy.use(location=0)
        self.lut.use(location=1)
        u("u_gwiazdy", 0)
        u("u_lut", 1)

    def fbo(self, szer, wys):
        """Bufor obrazu (tekstura RGBA8) o danym rozmiarze – tworzony raz i pamiętany."""
        if (szer, wys) not in self._fbo:
            if len(self._fbo) > 4:                    # nie trzymamy w pamięci zbyt wielu
                for f in self._fbo.values():
                    f.color_attachments[0].release()
                    f.release()
                self._fbo.clear()
            tex = self.ctx.texture((szer, wys), 4)
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self._fbo[(szer, wys)] = self.ctx.framebuffer(color_attachments=[tex])
        return self._fbo[(szer, wys)]

    def rysuj(self, scena, szer, wys, kafelek=None):
        """Liczy obraz do bufora GPU. Zwraca bufor (jego tekstura to gotowy obraz)."""
        fbo = self.fbo(szer, wys)
        self.ustaw_scene(scena, szer, wys)
        # W oknie Qt mieszanie kolorów (blending) bywa włączone – wtedy kanał alfa (status
        # promienia) przyciemniałby obraz. Liczymy zawsze bez mieszania.
        self.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        fbo.use()
        if kafelek is None:
            fbo.viewport = (0, 0, szer, wys)
            self.vao.render(moderngl.TRIANGLE_STRIP)
        else:
            for y in range(0, wys, kafelek):
                for x in range(0, szer, kafelek):
                    fbo.viewport = (x, y, min(kafelek, szer - x), min(kafelek, wys - y))
                    self.vao.render(moderngl.TRIANGLE_STRIP)
                    self.ctx.finish()                 # krótkie polecenia dla sterownika
        return fbo

    def renderuj(self, scena, szer, wys, kafelek=256):
        """Liczy obraz i przenosi go do pamięci komputera.

        Zwraca (obraz float 0–1 (wys, szer, 3), status (wys, szer), czas [s])."""
        start = time.perf_counter()
        fbo = self.rysuj(scena, szer, wys, kafelek)
        dane = np.frombuffer(fbo.read(components=4, alignment=1), dtype=np.uint8)
        czas = time.perf_counter() - start
        dane = dane.reshape(wys, szer, 4)[::-1]       # OpenGL liczy wiersze od dołu
        obraz = dane[..., :3].astype(float) / 255.0
        status = np.rint(dane[..., 3] / 255.0 * 4.0).astype(int)
        return obraz, status, czas

    def wyswietl(self, tekstura, fbo_ekranu, szer, wys):
        """Rysuje gotowy obraz (teksturę) na ekranie, dopasowując go do rozmiaru okna."""
        self.ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST)
        fbo_ekranu.use()
        fbo_ekranu.viewport = (0, 0, szer, wys)
        tekstura.use(location=0)
        self.prog_wysw["u_obraz"].value = 0
        self.vao_wysw.render(moderngl.TRIANGLE_STRIP)
