"""Aplikacja okienkowa: podgląd czarnej dziury na żywo (GPU) z panelem parametrów.

Uruchomienie (w katalogu etapu):
    python app.py

Sterowanie:
    przeciągnij lewym przyciskiem myszy  – obrót kamery wokół czarnej dziury
    kółko myszy                          – przybliżanie / oddalanie
    Ctrl + kółko                         – pole widzenia (zoom obiektywu)
    panel po prawej                      – parametry kamery, dysku, efektów i tła

Jak to działa:
    - obraz liczy karta graficzna (bh/gpu.py + bh/shadery/promienie.frag),
    - liczymy tylko wtedy, gdy coś się zmieniło (a nie 60 razy na sekundę bez potrzeby),
    - podczas przeciągania myszą/suwakiem liczymy obraz w obniżonej rozdzielczości,
      a po chwili bezruchu – w pełnej (tak aplikacja nie "przycina" się na słabszych kartach),
    - "Zapisz obraz PNG" liczy obraz w wybranej rozdzielczości kafelkami.

Opcja do dokumentacji: python app.py --zrzut okno.png  (zapisuje zrzut okna i kończy).
"""

import argparse
import sys
import time
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import moderngl
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMainWindow, QMessageBox, QPushButton, QScrollArea, QSlider,
                               QVBoxLayout, QWidget)

from bh.gpu import RendererGPU
from bh.render import zapisz_png
from bh.scena import DOMYSLNY, PRESETY, Scena

KATALOG = Path(__file__).resolve().parent

EFEKTY = {"Pełne (Doppler + grawitacja)": "pelne", "Tylko grawitacyjne": "grawitacyjne",
          "Wyłączone": "brak"}
NIEBA = {"Gwiazdy": "gwiazdy", "Koło barw (diagnostyka)": "kolo", "Siatka (diagnostyka)": "siatka"}
WYGLADY = {"Temperatura (realistyczny)": "temperatura", "Szachownica (diagnostyka)": "szachownica"}
JAKOSCI = {"100% (pełna)": 1.0, "75%": 0.75, "50%": 0.5, "25% (słaba karta)": 0.25}
ROZDZIELCZOSCI = {"1280 × 720": (1280, 720), "1920 × 1080": (1920, 1080),
                  "2560 × 1440": (2560, 1440), "3840 × 2160 (4K)": (3840, 2160)}


# =============================================================================
# Okno z obrazem liczonym na GPU
# =============================================================================

class Podglad(QOpenGLWidget):
    kamera_zmieniona = Signal()             # mysz zmieniła kamerę
    klatka = Signal(float, int, int)        # czas liczenia [ms], szerokość, wysokość
    blad = Signal(str)

    def __init__(self, scena):
        super().__init__()
        self.scena = scena
        self.jakosc = 1.0                    # ułamek rozdzielczości okna
        self.w_ruchu = False                 # podczas zmian: obniżona rozdzielczość
        self.renderer = None
        self.nazwa_karty = "?"
        self._ostatnia = None                # (scena, szer, wys) ostatnio policzonego obrazu
        self._fbo = None
        self._mysz = None
        self._spoczynek = QTimer(self, singleShot=True, interval=300)
        self._spoczynek.timeout.connect(self._koniec_ruchu)
        self.setMinimumSize(320, 180)
        self.setMouseTracking(False)

    # --- OpenGL ---------------------------------------------------------------------
    def initializeGL(self):
        try:
            self.ctx = moderngl.create_context()
            self.renderer = RendererGPU(self.ctx)
            self.nazwa_karty = self.ctx.info.get("GL_RENDERER", "?")
        except Exception as e:                # brak OpenGL 3.3 albo błąd shadera
            self.renderer = None
            QTimer.singleShot(0, lambda: self.blad.emit(str(e)))

    def paintGL(self):
        if self.renderer is None:
            return
        dpr = self.devicePixelRatioF()
        szer, wys = int(self.width() * dpr), int(self.height() * dpr)
        skala = self.jakosc * (0.4 if self.w_ruchu else 1.0)
        sw, sh = max(32, int(szer * skala)), max(18, int(wys * skala))
        if self._ostatnia != (self.scena, sw, sh):
            start = time.perf_counter()
            kafelek = 512 if sw * sh > 1_500_000 else None
            self._fbo = self.renderer.rysuj(self.scena, sw, sh, kafelek)
            self.ctx.finish()
            self._ostatnia = (self.scena, sw, sh)
            self.klatka.emit((time.perf_counter() - start) * 1000.0, sw, sh)
        ekran = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        self.renderer.wyswietl(self._fbo.color_attachments[0], ekran, szer, wys)

    # --- zmiany sceny -------------------------------------------------------------------
    def ustaw_scene(self, scena, w_ruchu=True):
        if scena == self.scena:
            return
        self.scena = scena
        if w_ruchu:
            self.w_ruchu = True
            self._spoczynek.start()
        self.update()

    def _koniec_ruchu(self):
        self.w_ruchu = False
        self.update()

    # --- mysz ------------------------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._mysz = e.position()

    def mouseMoveEvent(self, e):
        if self._mysz is None:
            return
        d = e.position() - self._mysz
        self._mysz = e.position()
        s = self.scena
        azymut = (s.azymut - 0.3 * d.x() + 180.0) % 360.0 - 180.0
        inkl = min(89.0, max(-89.0, s.inklinacja + 0.3 * d.y()))
        self.ustaw_scene(s.zmien(azymut=azymut, inklinacja=inkl))
        self.kamera_zmieniona.emit()

    def mouseReleaseEvent(self, e):
        self._mysz = None

    def wheelEvent(self, e):
        kroki = e.angleDelta().y() / 120.0
        s = self.scena
        if e.modifiers() & Qt.ControlModifier:
            self.ustaw_scene(s.zmien(fov=min(120.0, max(10.0, s.fov * 0.93 ** kroki))))
        else:
            self.ustaw_scene(s.zmien(r=min(200.0, max(2.0, s.r * 0.9 ** kroki))))
        self.kamera_zmieniona.emit()

    # --- zapis do pliku -------------------------------------------------------------------
    def renderuj_do_pliku(self, szer, wys, plik):
        self.makeCurrent()
        try:
            obraz, _, czas = self.renderer.renderuj(self.scena, szer, wys, kafelek=256)
        finally:
            self.doneCurrent()
        zapisz_png(obraz, plik)
        self._ostatnia = None                 # bufor ekranu mógł zostać zwolniony
        self.update()
        return czas


# =============================================================================
# Panel parametrów
# =============================================================================

class Suwak(QWidget):
    """Suwak + pole z liczbą, zsynchronizowane."""
    zmiana = Signal(float)

    def __init__(self, od, do, krok, miejsca=1, jednostka=""):
        super().__init__()
        self._od, self._krok = od, krok
        self.suwak = QSlider(Qt.Horizontal)
        self.suwak.setRange(0, int(round((do - od) / krok)))
        self.pole = QDoubleSpinBox()
        self.pole.setRange(od, do)
        self.pole.setDecimals(miejsca)
        self.pole.setSingleStep(krok)
        if jednostka:
            self.pole.setSuffix(f" {jednostka}")
        self.pole.setFixedWidth(96)
        uk = QHBoxLayout(self)
        uk.setContentsMargins(0, 0, 0, 0)
        uk.addWidget(self.suwak, 1)
        uk.addWidget(self.pole)
        self.suwak.valueChanged.connect(self._z_suwaka)
        self.pole.valueChanged.connect(self._z_pola)

    def _z_suwaka(self, i):
        w = self._od + i * self._krok
        with QSignalBlocker(self.pole):
            self.pole.setValue(w)
        self.zmiana.emit(w)

    def _z_pola(self, w):
        with QSignalBlocker(self.suwak):
            self.suwak.setValue(int(round((w - self._od) / self._krok)))
        self.zmiana.emit(w)

    def wartosc(self):
        return self.pole.value()

    def ustaw(self, w):
        with QSignalBlocker(self.pole), QSignalBlocker(self.suwak):
            self.pole.setValue(w)
            self.suwak.setValue(int(round((w - self._od) / self._krok)))


def _klucz(slownik, wartosc):
    return next(k for k, v in slownik.items() if v == wartosc)


class Panel(QWidget):
    scena_zmieniona = Signal(object)
    jakosc_zmieniona = Signal(float)
    zapisz = Signal(int, int)

    def __init__(self):
        super().__init__()
        uk = QVBoxLayout(self)

        # preset
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETY))
        self.preset.setCurrentText(DOMYSLNY)
        g = QGroupBox("Gotowe ustawienia")
        f = QFormLayout(g)
        f.addRow(self.preset)
        uk.addWidget(g)

        # kamera
        self.r = Suwak(2.0, 100.0, 0.1, 1, "r_s")
        self.inkl = Suwak(-89.0, 89.0, 0.5, 1, "°")
        self.azymut = Suwak(-180.0, 180.0, 0.5, 1, "°")
        self.fov = Suwak(10.0, 120.0, 0.5, 1, "°")
        g = QGroupBox("Kamera")
        f = QFormLayout(g)
        f.addRow("Odległość", self.r)
        f.addRow("Nad dyskiem", self.inkl)
        f.addRow("Azymut", self.azymut)
        f.addRow("Pole widzenia", self.fov)
        uk.addWidget(g)

        # dysk
        self.dysk = QCheckBox("Dysk akrecyjny")
        self.r_zew = Suwak(3.5, 40.0, 0.5, 1, "r_s")
        self.t_max = Suwak(1000.0, 40000.0, 100.0, 0, "K")
        self.przezr = Suwak(0.0, 0.95, 0.05, 2)
        self.wyglad = QComboBox()
        self.wyglad.addItems(list(WYGLADY))
        g = QGroupBox("Dysk")
        f = QFormLayout(g)
        f.addRow(self.dysk)
        f.addRow("Promień zewn.", self.r_zew)
        f.addRow("Temperatura max", self.t_max)
        f.addRow("Przezroczystość", self.przezr)
        f.addRow("Wygląd", self.wyglad)
        uk.addWidget(g)

        # efekty i tło
        self.efekty = QComboBox()
        self.efekty.addItems(list(EFEKTY))
        self.ekspozycja = Suwak(0.05, 5.0, 0.05, 2)
        self.niebo = QComboBox()
        self.niebo.addItems(list(NIEBA))
        self.grawitacja = QCheckBox("Grawitacja (zakrzywienie światła)")
        g = QGroupBox("Efekty i tło")
        f = QFormLayout(g)
        f.addRow("Efekty barwne", self.efekty)
        f.addRow("Ekspozycja", self.ekspozycja)
        f.addRow("Tło", self.niebo)
        f.addRow(self.grawitacja)
        uk.addWidget(g)

        # jakość i zapis
        self.jakosc = QComboBox()
        self.jakosc.addItems(list(JAKOSCI))
        self.k = Suwak(0.005, 0.1, 0.005, 3)
        self.rozdz = QComboBox()
        self.rozdz.addItems(list(ROZDZIELCZOSCI))
        self.rozdz.setCurrentText("1920 × 1080")
        self.przycisk = QPushButton("Zapisz obraz PNG…")
        g = QGroupBox("Jakość i zapis")
        f = QFormLayout(g)
        f.addRow("Podgląd", self.jakosc)
        f.addRow("Krok RK4 (k)", self.k)
        f.addRow("Rozdzielczość", self.rozdz)
        f.addRow(self.przycisk)
        uk.addWidget(g)

        pomoc = QLabel("Mysz: przeciągnij – obrót kamery, kółko – odległość,\n"
                       "Ctrl + kółko – pole widzenia.")
        pomoc.setStyleSheet("color: gray")
        uk.addWidget(pomoc)
        uk.addStretch(1)

        self.ustaw_z_sceny(PRESETY[DOMYSLNY])

        # sygnały
        self.preset.currentTextChanged.connect(lambda n: self._preset(n))
        for s in (self.r, self.inkl, self.azymut, self.fov, self.r_zew, self.t_max,
                  self.przezr, self.ekspozycja, self.k):
            s.zmiana.connect(lambda _: self._zmiana())
        for c in (self.wyglad, self.efekty, self.niebo):
            c.currentTextChanged.connect(lambda _: self._zmiana())
        for c in (self.dysk, self.grawitacja):
            c.toggled.connect(lambda _: self._zmiana())
        self.jakosc.currentTextChanged.connect(lambda n: self.jakosc_zmieniona.emit(JAKOSCI[n]))
        self.przycisk.clicked.connect(lambda: self.zapisz.emit(*ROZDZIELCZOSCI[self.rozdz.currentText()]))

    # scena <-> kontrolki
    def ustaw_z_sceny(self, s):
        for suwak, w in ((self.r, s.r), (self.inkl, s.inklinacja), (self.azymut, s.azymut),
                         (self.fov, s.fov), (self.r_zew, s.r_zew), (self.t_max, s.t_max),
                         (self.przezr, 1.0 - s.nieprzezroczystosc), (self.ekspozycja, s.ekspozycja),
                         (self.k, s.k)):
            suwak.ustaw(w)
        for combo, slownik, w in ((self.wyglad, WYGLADY, s.wyglad), (self.efekty, EFEKTY, s.efekty),
                                  (self.niebo, NIEBA, s.niebo)):
            with QSignalBlocker(combo):
                combo.setCurrentText(_klucz(slownik, w))
        for box, w in ((self.dysk, s.dysk), (self.grawitacja, s.grawitacja)):
            with QSignalBlocker(box):
                box.setChecked(w)

    def scena(self):
        return Scena(r=self.r.wartosc(), inklinacja=self.inkl.wartosc(),
                     azymut=self.azymut.wartosc(), fov=self.fov.wartosc(),
                     dysk=self.dysk.isChecked(), r_zew=self.r_zew.wartosc(),
                     t_max=self.t_max.wartosc(), nieprzezroczystosc=1.0 - self.przezr.wartosc(),
                     wyglad=WYGLADY[self.wyglad.currentText()],
                     efekty=EFEKTY[self.efekty.currentText()],
                     ekspozycja=self.ekspozycja.wartosc(),
                     niebo=NIEBA[self.niebo.currentText()],
                     grawitacja=self.grawitacja.isChecked(), k=self.k.wartosc())

    def _preset(self, nazwa):
        self.ustaw_z_sceny(PRESETY[nazwa])
        self.scena_zmieniona.emit(self.scena())

    def _zmiana(self):
        self.scena_zmieniona.emit(self.scena())


# =============================================================================
# Okno główne
# =============================================================================

class Okno(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Czarna dziura Schwarzschilda – podgląd na żywo (GPU)")
        self.panel = Panel()
        self.podglad = Podglad(self.panel.scena())

        przewijanie = QScrollArea()
        przewijanie.setWidget(self.panel)
        przewijanie.setWidgetResizable(True)
        przewijanie.setFixedWidth(370)
        srodek = QWidget()
        uk = QHBoxLayout(srodek)
        uk.setContentsMargins(0, 0, 0, 0)
        uk.addWidget(self.podglad, 1)
        uk.addWidget(przewijanie)
        self.setCentralWidget(srodek)
        self.resize(1360, 760)

        self.info = QLabel()
        self.statusBar().addPermanentWidget(self.info)

        self.panel.scena_zmieniona.connect(self.podglad.ustaw_scene)
        self.panel.jakosc_zmieniona.connect(self._jakosc)
        self.panel.zapisz.connect(self._zapisz)
        self.podglad.kamera_zmieniona.connect(lambda: self.panel.ustaw_z_sceny(self.podglad.scena))
        self.podglad.klatka.connect(self._klatka)
        self.podglad.blad.connect(self._blad)

    def _jakosc(self, j):
        self.podglad.jakosc = j
        self.podglad.update()

    def _klatka(self, ms, szer, wys):
        fps = 1000.0 / ms if ms > 0 else 0.0
        self.info.setText(f"GPU: {self.podglad.nazwa_karty}   |   {szer}×{wys}   |   "
                          f"klatka {ms:.0f} ms (≈{fps:.0f} FPS)")

    def _zapisz(self, szer, wys):
        domyslny = KATALOG / "wyniki" / f"render_{datetime.now():%Y%m%d_%H%M%S}.png"
        domyslny.parent.mkdir(exist_ok=True)
        plik, _ = QFileDialog.getSaveFileName(self, "Zapisz obraz", str(domyslny), "PNG (*.png)")
        if not plik:
            return
        self.statusBar().showMessage(f"Liczę obraz {szer}×{wys}…")
        QApplication.processEvents()
        czas = self.podglad.renderuj_do_pliku(szer, wys, plik)
        self.statusBar().showMessage(f"Zapisano {plik} ({szer}×{wys}, {czas:.1f} s)", 8000)

    def _blad(self, tekst):
        QMessageBox.critical(self, "Brak OpenGL 3.3",
                             "Nie udało się uruchomić obliczeń na karcie graficznej.\n\n"
                             "Potrzebny jest OpenGL 3.3 (zaktualizuj sterownik karty; przez "
                             "Pulpit zdalny OpenGL często nie działa).\n"
                             "Obrazy można dalej liczyć na CPU: python render.py\n\n"
                             f"Szczegóły: {tekst}")


def main():
    p = argparse.ArgumentParser(description="Czarna dziura – podgląd na żywo (GPU).")
    p.add_argument("--preset", choices=list(PRESETY), default=DOMYSLNY)
    p.add_argument("--zrzut", type=Path, help="zapisz zrzut okna do pliku i zakończ")
    a = p.parse_args()

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication(sys.argv[:1])
    okno = Okno()
    if a.preset != DOMYSLNY:
        okno.panel.preset.setCurrentText(a.preset)

    if a.zrzut:                               # podłączamy przed show(): pierwsza klatka
        zrobiony = []                         # może powstać już w trakcie show()

        def zrob():
            if zrobiony or okno.podglad.w_ruchu:
                return
            zrobiony.append(True)
            okno.grab().save(str(a.zrzut))
            app.quit()
        okno.podglad.klatka.connect(lambda *_: QTimer.singleShot(400, zrob))
        QTimer.singleShot(30_000, app.quit)
    okno.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
