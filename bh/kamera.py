"""Wirtualna kamera: z jakiego miejsca patrzymy i w którą stronę leci promień każdego piksela.

Układ współrzędnych: czarna dziura w (0, 0, 0), oś z to "góra" świata.
Kamera stoi na kuli o promieniu r i zawsze patrzy na środek czarnej dziury.

  inklinacja – kąt nad płaszczyzną x-y (0° = "na równiku", 90° = nad biegunem) [stopnie]
  azymut     – obrót wokół osi z (0° = kamera na osi +x)                       [stopnie]
  fov        – poziome pole widzenia, czyli jak szeroki kawałek świata widać [stopnie]
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Kamera:
    r: float = 15.0
    inklinacja: float = 0.0
    azymut: float = 0.0
    fov: float = 60.0
    szer: int = 640
    wys: int = 360

    # --- położenie i osie kamery -------------------------------------------------
    def pozycja(self):
        i, a = np.radians(self.inklinacja), np.radians(self.azymut)
        return self.r * np.array([np.cos(i) * np.cos(a), np.cos(i) * np.sin(a), np.sin(i)])

    def osie(self):
        """Trzy prostopadłe wektory jednostkowe: przód (na dziurę), prawo, góra."""
        przod = -self.pozycja() / self.r
        gora_swiata = np.array([0.0, 0.0, 1.0])
        if abs(przod @ gora_swiata) > 0.999:          # kamera prawie nad biegunem
            gora_swiata = np.array([0.0, 1.0, 0.0])
        prawo = np.cross(przod, gora_swiata)
        prawo /= np.linalg.norm(prawo)
        gora = np.cross(prawo, przod)
        return przod, prawo, gora

    def ogniskowa_px(self):
        """Odległość "oka" od ekranu w pikselach: f = (szer/2) / tan(fov/2)."""
        return 0.5 * self.szer / np.tan(np.radians(self.fov) / 2)

    # --- kierunki pikseli -----------------------------------------------------------
    def kierunki_pikseli(self):
        """Jednostkowy kierunek patrzenia przez środek każdego piksela, kształt (wys, szer, 3).

        Ekran to prostokąt ustawiony przed okiem kamery. Piksel (kolumna, wiersz)
        to punkt na tym ekranie, a kierunek to strzałka od oka do tego punktu.
        """
        przod, prawo, gora = self.osie()
        f = self.ogniskowa_px()
        u = (np.arange(self.szer) + 0.5 - 0.5 * self.szer) / f      # w prawo
        v = (0.5 * self.wys - np.arange(self.wys) - 0.5) / f        # w górę
        uu, vv = np.meshgrid(u, v)
        d = przod + uu[..., None] * prawo + vv[..., None] * gora
        return d / np.linalg.norm(d, axis=-1, keepdims=True)

    def piksel_dla_kierunku(self, d):
        """Odwrotność kierunki_pikseli: (kolumna, wiersz) dla kierunku d (do testów)."""
        przod, prawo, gora = self.osie()
        d = np.asarray(d, dtype=float)
        f = self.ogniskowa_px()
        z = d @ przod
        return 0.5 * self.szer + f * (d @ prawo) / z - 0.5, 0.5 * self.wys - f * (d @ gora) / z - 0.5


def promienie_kamery(kamera, kierunki=None, grawitacja=True):
    """Warunki początkowe (x0, v0) dla promieni wszystkich pikseli, kształt (N, 3).

    grawitacja=False: płaska przestrzeń, kierunki zostają bez zmian (bez poprawki).

    Poprawka √(1 − 1/r): blisko czarnej dziury przestrzeń jest "rozciągnięta" w kierunku
    do środka. Kamera mierzy kąty w prawdziwej przestrzeni, a my liczymy na płaskiej
    "mapie", więc składową radialną kierunku skracamy o √(1 − 1/r) – tak jak w etapie 1
    (funkcja promienie_z_kamery). Dzięki temu b = r·sin ψ / √(1 − 1/r), zgodnie z OTW.
    """
    if kierunki is None:
        kierunki = kamera.kierunki_pikseli()
    n = kierunki.reshape(-1, 3)
    pos = kamera.pozycja()
    r_hat = pos / kamera.r
    radialna = (n @ r_hat)[:, None] * r_hat[None, :]
    skrot = np.sqrt(1.0 - 1.0 / kamera.r) if grawitacja else 1.0
    v0 = skrot * radialna + (n - radialna)
    x0 = np.broadcast_to(pos, v0.shape).copy()
    return x0, v0
