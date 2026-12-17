"""Descarga los insumos fijos de la alerta para Antioquia (se corre una sola vez).

    python descargar.py

Deja en datos/: municipios, inventario de movimientos en masa, geología, fallas y DEM (Copernicus GLO-90).
"""
import io
import json
from pathlib import Path

import geopandas as gpd
import rasterio
import requests
from rasterio.merge import merge
from rasterio.warp import Resampling, calculate_default_transform, reproject

DATOS = Path(__file__).parent / "datos"
SGC = "https://services1.arcgis.com/Og2nrTKe5bptW02d/arcgis/rest/services"
CAPAS = {  # servicios ArcGIS públicos del SGC (CC BY 4.0)
    "inventario": f"{SGC}/Inventario_de_movimientos_en_masa/FeatureServer/0",
    "geologia": f"{SGC}/Unidades_Cronoestratigráficas_2023/FeatureServer/0",
    "fallas": f"{SGC}/MAPAGEOLOGIA/FeatureServer/1",
}
GEOBOUNDARIES = "https://www.geoboundaries.org/api/current/gbOpen/COL/{}/"
CRS = "EPSG:9377"  # MAGNA-SIRGAS Origen Nacional, en metros


def arcgis(url, bbox):
    """Todas las entidades de una capa ArcGIS dentro del bbox (lon/lat), paginando."""
    feats, offset = [], 0
    while True:
        r = requests.get(f"{url}/query", timeout=120, params={
            "where": "1=1", "outFields": "*", "outSR": 4326, "f": "geojson", "resultOffset": offset,
            "geometry": ",".join(map(str, bbox)), "geometryType": "esriGeometryEnvelope", "inSR": 4326})
        r.raise_for_status()
        datos = r.json()
        if "error" in datos:
            raise RuntimeError(f"{url}: {datos['error']}")
        lote = datos.get("features", [])
        feats += lote
        if not lote or not datos.get("properties", {}).get("exceededTransferLimit"):
            break
        offset += len(lote)
    return gpd.GeoDataFrame.from_features(feats, crs=4326)


def municipios():
    def bajar(nivel):
        # shortcut: geometría simplificada de geoBoundaries; basta para agregar por municipio
        url = requests.get(GEOBOUNDARIES.format(nivel), timeout=60).json()["simplifiedGeometryGeoJSON"]
        r = requests.get(url, timeout=300)  # el servidor rechaza el cliente urllib de geopandas (403)
        r.raise_for_status()
        return gpd.read_file(io.BytesIO(r.content))
    antioquia = bajar("ADM1").query("shapeName.str.contains('Antioquia')", engine="python")
    adm2 = bajar("ADM2")
    dentro = adm2.representative_point().within(antioquia.union_all())
    return adm2[dentro][["shapeName", "shapeID", "geometry"]].rename(columns={"shapeName": "municipio"})


def dem(bbox, destino):
    """Mosaico GLO-90 recortado al bbox y reproyectado a EPSG:9377 con píxel de 90 m."""
    fuentes = []
    for lat in range(int(bbox[1]), int(bbox[3]) + 1):
        for lon in range(int(bbox[0]) - 1, int(bbox[2]) + 1):
            nombre = f"Copernicus_DSM_COG_30_N{lat:02d}_00_W{-lon:03d}_00_DEM"
            url = f"https://copernicus-dem-90m.s3.amazonaws.com/{nombre}/{nombre}.tif"
            if requests.head(url, timeout=30).status_code == 200:  # las teselas de mar no existen
                fuentes.append(rasterio.open(f"/vsicurl/{url}"))
    mosaico, transf = merge(fuentes, bounds=bbox)
    perfil = fuentes[0].profile | {"height": mosaico.shape[1], "width": mosaico.shape[2], "transform": transf}
    t, w, h = calculate_default_transform(perfil["crs"], CRS, perfil["width"], perfil["height"], *bbox, resolution=90)
    perfil |= {"crs": CRS, "transform": t, "width": w, "height": h, "driver": "GTiff", "compress": "deflate",
               "nodata": -9999, "dtype": "float32", "tiled": True}
    with rasterio.open(destino, "w", **perfil) as out:
        reproject(mosaico, rasterio.band(out, 1), src_transform=transf, src_crs=fuentes[0].crs,
                  dst_transform=t, dst_crs=CRS, resampling=Resampling.bilinear, dst_nodata=-9999)


def main():
    DATOS.mkdir(exist_ok=True)
    muni = municipios()
    muni.to_file(DATOS / "municipios.geojson")
    bbox = [round(v, 2) for v in muni.total_bounds]
    print(f"{len(muni)} municipios, bbox {bbox}")
    for nombre, url in CAPAS.items():
        capa = arcgis(url, bbox)
        capa.to_file(DATOS / f"{nombre}.geojson")
        print(nombre, len(capa))
    dem(bbox, DATOS / "dem_90m.tif")
    print("DEM listo")
    (DATOS / "bbox.json").write_text(json.dumps(bbox))


if __name__ == "__main__":
    main()
