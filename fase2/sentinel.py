"""Recorta escenas Sentinel-2 L2A (AWS Open Data, sin cuenta) y el DEM GLO-30 para una zona.

    python fase2/sentinel.py

Deja en fase2/datos/: venecia_<fecha>.tif (11 bandas a 10 m + SCL) y venecia_dem.tif en la misma malla.
"""
from pathlib import Path

import numpy as np
import rasterio
import requests
from rasterio.warp import Resampling, reproject, transform_bounds

DATOS = Path(__file__).parent / "datos"
STAC = "https://earth-search.aws.element84.com/v1"
# Venecia (Antioquia): recuadro de ~20 km alrededor de la cabecera y del Cerro Bravo
ZONA = (-75.83, 5.87, -75.65, 6.05)
ESCENAS = {"antes": "S2B_18NVM_20240601_0_L2A", "despues": "S2B_18NVM_20240714_0_L2A",
           "despues2": "S2A_18NVM_20240818_0_L2A"}
# Bandas de Landslide4Sense (B1-B12) sin B10, que no existe en L2A
BANDAS = ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3", "nir", "nir09", "swir16", "swir22"]
CRS = "EPSG:32618"
RES = 10


def malla():
    izq, abajo, der, arriba = transform_bounds("EPSG:4326", CRS, *ZONA)
    ancho, alto = int((der - izq) // RES), int((arriba - abajo) // RES)
    return rasterio.transform.from_origin(izq, arriba, RES, RES), ancho, alto


def leer(url, transf, ancho, alto, resampling):
    out = np.zeros((alto, ancho), "float32")
    with rasterio.open(url) as src:
        reproject(rasterio.band(src, 1), out, dst_transform=transf, dst_crs=CRS, resampling=resampling)
    return out


def escena(nombre, item_id):
    item = requests.get(f"{STAC}/collections/sentinel-2-l2a/items/{item_id}", timeout=60).json()
    transf, ancho, alto = malla()
    capas = [leer(item["assets"][b]["href"], transf, ancho, alto, Resampling.bilinear) for b in BANDAS]
    capas.append(leer(item["assets"]["scl"]["href"], transf, ancho, alto, Resampling.nearest))
    perfil = {"driver": "GTiff", "crs": CRS, "transform": transf, "width": ancho, "height": alto,
              "count": len(capas), "dtype": "float32", "compress": "deflate", "tiled": True}
    with rasterio.open(DATOS / f"venecia_{nombre}.tif", "w", **perfil) as o:
        o.write(np.stack(capas))
        o.descriptions = tuple(BANDAS + ["scl"])
    scl = capas[-1]
    nubes = np.isin(scl, [3, 8, 9, 10]).mean()  # sombra, nubes media/alta, cirros
    print(nombre, item["properties"]["datetime"][:10], f"nubes en la zona: {nubes:.0%}")


def dem():
    nombre = "Copernicus_DSM_COG_10_N05_00_W076_00_DEM"
    transf, ancho, alto = malla()
    z = leer(f"/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{nombre}/{nombre}.tif", transf, ancho, alto,
             Resampling.bilinear)
    perfil = {"driver": "GTiff", "crs": CRS, "transform": transf, "width": ancho, "height": alto, "count": 1,
              "dtype": "float32", "compress": "deflate"}
    with rasterio.open(DATOS / "venecia_dem.tif", "w", **perfil) as o:
        o.write(z, 1)


if __name__ == "__main__":
    DATOS.mkdir(exist_ok=True)
    for n, i in ESCENAS.items():
        escena(n, i)
    dem()
