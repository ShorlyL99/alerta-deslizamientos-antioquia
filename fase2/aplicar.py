"""Aplica la U-Net entrenada al evento de Venecia (25 de junio de 2024) antes y después.

    python fase2/aplicar.py

Detecciones nuevas = deslizamiento según la U-Net el 18/08/2024 y no el 01/06/2024.
Se comparan con una referencia aproximada: pérdida fuerte de NDVI en ladera entre ambas fechas.
Salidas en fase2/salidas/: venecia_unet_nuevos.tif, metricas_venecia.json y venecia_unet.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import torch
from scipy import ndimage

from unet import UNet, estandarizar, metricas

BASE = Path(__file__).parent
DATOS, SALIDAS = BASE / "datos", BASE / "salidas"
TAM, PASO = 128, 64
NUBES = [3, 8, 9, 10]  # SCL: sombra de nube, nubes media y alta, cirros
VENTANA = (slice(1050, 1300), slice(1100, 1560))  # acercamiento a las cicatrices del evento


def entrada(nombre, pend, z):
    with rasterio.open(DATOS / f"venecia_{nombre}.tif") as s:
        x, perfil = s.read(), s.profile
    valido = (x[:11].sum(0) > 0) & ~np.isin(x[11], NUBES)
    return np.concatenate([x[:11], pend[None], z[None]]).astype("float32"), valido, x, perfil


@torch.no_grad()
def probabilidad(modelo, x, dispositivo):
    """Ventana deslizante de 128 px con solape de 64; cada parche se estandariza como en el entrenamiento."""
    _, alto, ancho = x.shape
    suma, n = np.zeros((alto, ancho), "float32"), np.zeros((alto, ancho), "float32")
    filas = list(range(0, alto - TAM + 1, PASO)) + [alto - TAM]
    cols = list(range(0, ancho - TAM + 1, PASO)) + [ancho - TAM]
    for r in filas:
        parches = np.stack([x[:, r:r + TAM, c:c + TAM] for c in cols])
        xb = torch.from_numpy(estandarizar(parches)).to(dispositivo)
        with torch.autocast(dispositivo.type, enabled=dispositivo.type == "cuda"):
            p = torch.sigmoid(modelo(xb)).float().cpu().numpy()[:, 0]
        for c, pc in zip(cols, p):
            suma[r:r + TAM, c:c + TAM] += pc
            n[r:r + TAM, c:c + TAM] += 1
    return suma / n


def main():
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = UNet().to(dispositivo)
    modelo.load_state_dict(torch.load(SALIDAS / "unet.pt", map_location=dispositivo))
    modelo.eval()
    umbral = json.loads((SALIDAS / "metricas_unet.json").read_text(encoding="utf-8"))["umbral"]

    with rasterio.open(DATOS / "venecia_dem.tif") as s:
        z = s.read(1)
    dy, dx = np.gradient(z, 10)
    pend = np.degrees(np.arctan(np.hypot(dx, dy))).astype("float32")

    xa, va, ra, perfil = entrada("antes", pend, z)
    xd, vd, rd, _ = entrada("despues2", pend, z)
    pa, pd_ = probabilidad(modelo, xa, dispositivo), probabilidad(modelo, xd, dispositivo)
    ok = va & vd
    nuevos = ok & (pd_ >= umbral) & (pa < umbral)
    nuevos = ndimage.binary_opening(nuevos)  # quita píxeles sueltos

    ndvi = lambda r: (r[7] - r[3]) / (r[7] + r[3] + 1e-6)
    referencia = ndimage.binary_opening(ok & (ndvi(ra) > 0.6) & (ndvi(rd) < 0.3) & (pend > 15))

    res = {"umbral": umbral, "area_detectada_ha": round(float(nuevos.sum()) * 0.01, 1),
           "area_referencia_ha": round(float(referencia.sum()) * 0.01, 1),
           "toda_la_zona": metricas(nuevos, referencia), "zona_del_evento": metricas(nuevos[VENTANA], referencia[VENTANA])}
    # Acierto por cicatriz: qué parte de las cicatrices de referencia toca al menos una detección
    lab, n = ndimage.label(referencia)
    tocadas = len(set(np.unique(lab[nuevos & (lab > 0)])) - {0})
    res["cicatrices_referencia"], res["cicatrices_detectadas"] = int(n), int(tocadas)
    (SALIDAS / "metricas_venecia.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))

    with rasterio.open(SALIDAS / "venecia_unet_nuevos.tif", "w",
                       **(perfil | {"count": 1, "dtype": "uint8", "nodata": 255})) as o:
        o.write(np.where(ok, nuevos, 255).astype("uint8"), 1)

    rgb = lambda r: np.clip(np.stack([r[3], r[2], r[1]], -1)[VENTANA] / 2500, 0, 1) ** 0.8
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.6))
    ax[0].imshow(rgb(ra)); ax[0].set_title("Antes · 1 jun 2024")
    ax[1].imshow(rgb(rd)); ax[1].set_title("Después · 18 ago 2024")
    ax[2].imshow(rgb(rd))
    ax[2].imshow(np.ma.masked_where(~referencia[VENTANA], referencia[VENTANA]), cmap="cool", alpha=0.55, vmin=0, vmax=1)
    ax[2].contour(nuevos[VENTANA], levels=[0.5], colors="#ff2d00", linewidths=0.9)
    ax[2].set_title("U-Net (contorno rojo) vs. referencia NDVI (cian)")
    for a in ax:
        a.set_axis_off()
    fig.savefig(SALIDAS / "venecia_unet.png", dpi=130, bbox_inches="tight")


if __name__ == "__main__":
    main()
