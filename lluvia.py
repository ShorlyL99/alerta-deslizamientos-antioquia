"""Lluvia antecedente y pronosticada por municipio de Antioquia (Open-Meteo, sin cuenta ni clave).

- Climatología: ERA5 diario 2015-2024 en una malla de 0.5°, que se descarga una vez y se guarda en datos/.
- Actual: lluvia de 30 días hasta el último día con ERA5 (unos 6 días de rezago) y pronóstico de 3 días.
Cada valor se expresa como percentil frente a la misma época del año en la climatología.
"""
import time
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

DATOS = Path(__file__).parent / "datos"
ARCHIVO = "https://archive-api.open-meteo.com/v1/archive"
PRONOSTICO = "https://api.open-meteo.com/v1/forecast"
CLIMA_INICIO, CLIMA_FIN = "2015-01-01", "2024-12-31"
VENTANA_DIAS = 15  # muestras de la climatología: ±15 días alrededor de la misma fecha del año
LOTE = 5  # puntos por petición


def _get(url, params, intentos=6):
    for i in range(intentos):
        r = requests.get(url, params=params, timeout=180)
        if r.status_code == 429:  # límite gratuito por minuto u hora: esperar y reintentar
            time.sleep(60 * (i + 1))
            continue
        r.raise_for_status()
        d = r.json()
        return d if isinstance(d, list) else [d]
    raise RuntimeError(f"Open-Meteo sigue limitando las peticiones: {url}")


def malla(muni):
    """Puntos de 0.5° dentro de Antioquia y el punto más cercano a cada municipio.

    shortcut: ERA5 tiene ~28 km de resolución; una malla de 0.5° basta y cabe en el límite gratuito
    de Open-Meteo. Pasar a CHIRPS (5 km) si se usa Earth Engine.
    """
    zona = muni.to_crs(4326).union_all().buffer(0.15)
    lon, lat = np.meshgrid(np.arange(-77.0, -73.49, 0.5), np.arange(5.5, 9.01, 0.5))
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(lon.ravel(), lat.ravel()), crs=4326)
    pts = pts[pts.within(zona)].reset_index(drop=True)
    pts["punto"] = pts.index
    centros = gpd.GeoDataFrame(muni[["municipio", "shapeID"]], geometry=muni.to_crs(9377).representative_point())
    asignado = gpd.sjoin_nearest(centros, pts.to_crs(9377)[["punto", "geometry"]], how="left")
    return pts, asignado[["municipio", "shapeID", "punto"]].drop_duplicates("shapeID")


def _serie(url, pts, **params):
    filas = []
    for i in range(0, len(pts), LOTE):
        sub = pts.iloc[i:i + LOTE]
        for p, d in zip(sub["punto"], _get(url, params | {
                "latitude": ",".join(f"{y:.2f}" for y in sub.geometry.y),
                "longitude": ",".join(f"{x:.2f}" for x in sub.geometry.x),
                "daily": "precipitation_sum", "timezone": "America/Bogota"})):
            filas.append(pd.DataFrame({"fecha": pd.to_datetime(d["daily"]["time"]), "punto": p,
                                       "mm": d["daily"]["precipitation_sum"]}))
    return pd.concat(filas, ignore_index=True)


def climatologia(pts):
    ruta = DATOS / "clima_era5_2015_2024.csv"
    if ruta.exists():
        return pd.read_csv(ruta, parse_dates=["fecha"])
    clima = _serie(ARCHIVO, pts, start_date=CLIMA_INICIO, end_date=CLIMA_FIN, models="era5")
    clima.to_csv(ruta, index=False)
    return clima


def percentil(clima, punto, dias, fin, valor):
    """Percentil de `valor` frente a las sumas de `dias` días que terminan en la misma época del año."""
    s = clima[clima["punto"] == punto].set_index("fecha")["mm"].rolling(dias).sum().dropna()
    dif = np.abs(s.index.dayofyear - pd.Timestamp(fin).dayofyear)
    muestras = s[np.minimum(dif, 365 - dif) <= VENTANA_DIAS]
    return float((muestras < valor).mean() * 100)


def lluvia_actual(muni, hoy=None):
    hoy = hoy or date.today()
    pts, asignado = malla(muni)
    clima = climatologia(pts)
    obs = _serie(ARCHIVO, pts, start_date=str(hoy - timedelta(days=45)), end_date=str(hoy), models="era5")
    ultimo = obs.dropna().groupby("punto")["fecha"].max().min()  # último día con ERA5 en todos los puntos
    obs = obs[(obs["fecha"] > ultimo - pd.Timedelta(days=30)) & (obs["fecha"] <= ultimo)]
    pron = _serie(PRONOSTICO, pts, forecast_days=4)
    pron = pron[pron["fecha"] > pd.Timestamp(hoy)].groupby("punto").head(3)  # mañana y los dos días siguientes

    filas = []
    for p in pts["punto"]:
        mm30 = float(obs.loc[obs["punto"] == p, "mm"].sum())
        mm3 = float(pron.loc[pron["punto"] == p, "mm"].sum())
        filas.append({"punto": p, "lluvia_30d_mm": round(mm30), "pct_30d": round(percentil(clima, p, 30, ultimo, mm30)),
                      "pronostico_3d_mm": round(mm3), "pct_3d": round(percentil(clima, p, 3, hoy, mm3))})
    por_punto = pd.DataFrame(filas)
    info = {"fin_30d": ultimo.date(), "pronostico_desde": hoy + timedelta(days=1), "puntos": len(pts)}
    return asignado.merge(por_punto, on="punto"), pts.merge(por_punto, on="punto"), info


if __name__ == "__main__":
    m = gpd.read_file(DATOS / "municipios.geojson")
    df, _, info = lluvia_actual(m)
    print(info)
    print(df.sort_values("pct_30d", ascending=False).head(10).to_string(index=False))
