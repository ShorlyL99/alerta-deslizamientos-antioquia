"""Boletín semanal de alerta por movimientos en masa en Antioquia.

    python alerta.py

Cruza la susceptibilidad de cada municipio (salidas/susceptibilidad_municipios.csv, de susceptibilidad.py)
con la lluvia de los últimos 30 días y la pronosticada para 3 días (lluvia.py) y escribe
boletines/alerta-AAAA-MM-DD.html y el índice boletines/index.html.
"""
import base64
import json
from datetime import date
from html import escape
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd

from lluvia import lluvia_actual

BASE = Path(__file__).parent
DATOS, SALIDAS, BOLETINES = BASE / "datos", BASE / "salidas", BASE / "boletines"
NIVELES = ["Verde", "Amarilla", "Naranja", "Roja"]
COLOR = {"Verde": "#7fbf7b", "Amarilla": "#fee08b", "Naranja": "#f46d43", "Roja": "#a50026"}
# filas: susceptibilidad del municipio (baja, media, alta); columnas: lluvia (normal, alta, muy alta)
MATRIZ = [["Verde", "Verde", "Amarilla"],
          ["Verde", "Amarilla", "Naranja"],
          ["Verde", "Naranja", "Roja"]]
SUSC = ["Baja", "Media", "Alta"]
LLUVIA = ["Normal", "Alta", "Muy alta"]


def clase_lluvia(pct):
    return 2 if pct >= 90 else 1 if pct >= 75 else 0


def nivel(susc_i, pct_30d, pct_3d):
    """Nivel por la lluvia ya caída; el pronóstico puede subirlo como máximo un nivel.

    El pronóstico (IFS) da más lluvia que ERA5, así que su percentil tiende a salir inflado.
    """
    base = MATRIZ[susc_i][clase_lluvia(pct_30d)]
    con_pron = MATRIZ[susc_i][max(clase_lluvia(pct_30d), clase_lluvia(pct_3d))]
    return NIVELES[min(NIVELES.index(con_pron), NIVELES.index(base) + 1)]


def tabla_alertas(susc, lluvia):
    df = susc.merge(lluvia.drop(columns="municipio"), on="shapeID")
    # terciles de los 125 municipios según el % de su área en susceptibilidad alta o muy alta
    df["susc_i"] = pd.qcut(df["pct_alta_muy_alta"].rank(method="first"), 3, labels=False)
    df["susceptibilidad"] = df["susc_i"].map(dict(enumerate(SUSC)))
    df["lluvia"] = [LLUVIA[max(clase_lluvia(a), clase_lluvia(b))] for a, b in zip(df["pct_30d"], df["pct_3d"])]
    df["nivel"] = [nivel(s, a, b) for s, a, b in zip(df["susc_i"], df["pct_30d"], df["pct_3d"])]
    df["orden"] = df["nivel"].map(NIVELES.index)
    return df.sort_values(["orden", "pct_30d"], ascending=False)


def mapa(muni, df):
    m = folium.Map(location=[7.0, -75.5], zoom_start=7, attr="Esri, HERE, Garmin, © OpenStreetMap",
                   tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}")
    capa = muni.merge(df[["shapeID", "nivel", "susceptibilidad", "lluvia_30d_mm", "pct_30d", "pronostico_3d_mm"]],
                      on="shapeID").to_crs(4326)
    folium.GeoJson(
        capa, style_function=lambda f: {"fillColor": COLOR[f["properties"]["nivel"]], "color": "#555",
                                        "weight": 0.5, "fillOpacity": 0.75},
        tooltip=folium.GeoJsonTooltip(
            ["municipio", "nivel", "susceptibilidad", "lluvia_30d_mm", "pct_30d", "pronostico_3d_mm"],
            aliases=["Municipio", "Alerta", "Susceptibilidad", "Lluvia 30 días (mm)", "Percentil", "Pronóstico 3 días (mm)"]),
    ).add_to(m)
    fig = folium.Figure(height=520)
    m.add_to(fig)
    return fig._repr_html_()


def img(ruta):
    return "data:image/png;base64," + base64.b64encode(ruta.read_bytes()).decode()


def html(df, muni, info, met, hoy):
    conteo = df["nivel"].value_counts().reindex(NIVELES, fill_value=0)
    alertas = df[df["nivel"] != "Verde"]
    resumen = [f"<b>{conteo['Roja']}</b> municipios en alerta roja, <b>{conteo['Naranja']}</b> en naranja y "
               f"<b>{conteo['Amarilla']}</b> en amarilla."]
    top = df.loc[df["pct_30d"].idxmax()]
    resumen.append(f"La lluvia de los últimos 30 días más inusual para la época está en <b>{escape(top['municipio'])}</b>: "
                   f"{top['lluvia_30d_mm']} mm, percentil {top['pct_30d']}.")
    por_pron = alertas[[clase_lluvia(b) > clase_lluvia(a) for a, b in zip(alertas["pct_30d"], alertas["pct_3d"])]]
    if len(por_pron):
        resumen.append(f"<b>{len(por_pron)}</b> de los municipios en alerta lo están por el pronóstico de los próximos 3 días "
                       f"(hasta {por_pron['pronostico_3d_mm'].max()} mm), no por la lluvia ya caída. Como el pronóstico "
                       f"suele dar más lluvia que ERA5, solo puede subir la alerta un nivel.")
    humedos = (df["pct_30d"] >= 75).sum()
    resumen.append(f"{humedos} de 125 municipios tienen lluvia de 30 días por encima del percentil 75.")
    filas = "".join(
        f'<tr><td><i style="background:{COLOR[r.nivel]}"></i>{r.nivel}</td><td>{escape(r.municipio)}</td>'
        f"<td>{r.susceptibilidad}</td><td>{r.lluvia_30d_mm}</td><td>{r.pct_30d}</td><td>{r.pronostico_3d_mm}</td><td>{r.pct_3d}</td></tr>"
        for r in alertas.itertuples()) or '<tr><td colspan="7">Ningún municipio en alerta esta semana.</td></tr>'
    matriz = "".join(f"<tr><th>{s}</th>" + "".join(f'<td style="background:{COLOR[n]}">{n}</td>' for n in fila) + "</tr>"
                     for s, fila in zip(SUSC, MATRIZ))
    gb, lr = met["Gradient boosting"], met["Regresión logística"]
    mv = met["clases"]["Muy alta"]
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Alerta por movimientos en masa · Antioquia · {hoy:%d/%m/%Y}</title>
<style>
 body{{font:15px/1.5 system-ui,Segoe UI,sans-serif;color:#1d2a22;max-width:980px;margin:0 auto;padding:24px;background:#fbfaf7}}
 h1{{font-size:26px;margin:0}} h2{{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #d9dccf;padding-bottom:4px}}
 .sub{{color:#5b6a60;margin:4px 0 20px}}
 .kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
 .kpi{{background:#fff;border:1px solid #e3e5da;border-left-width:6px;border-radius:8px;padding:12px}}
 .kpi b{{display:block;font-size:26px;font-variant-numeric:tabular-nums}} .kpi span{{color:#5b6a60;font-size:13px}}
 .dos{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} img{{width:100%}}
 table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}} td,th{{text-align:left;padding:5px 8px;border-bottom:1px solid #eceee5}}
 th{{font-size:13px;color:#5b6a60}} td i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
 .matriz td{{text-align:center;font-size:13px}} .nota{{color:#5b6a60;font-size:13px}}
 footer{{margin-top:32px;color:#5b6a60;font-size:12px}}
 @media(max-width:700px){{.kpis{{grid-template-columns:1fr 1fr}}.dos{{grid-template-columns:1fr}}}}
</style></head><body>
<h1>Alerta por movimientos en masa · Antioquia</h1>
<p class="sub">Boletín del {hoy:%d/%m/%Y}. Lluvia de 30 días hasta el {info['fin_30d']:%d/%m/%Y} y pronóstico desde el {info['pronostico_desde']:%d/%m/%Y} (3 días).</p>
<div class="kpis">{"".join(f'<div class="kpi" style="border-left-color:{COLOR[n]}"><b>{conteo[n]}</b><span>municipios en {n.lower()}</span></div>' for n in reversed(NIVELES))}</div>
<h2>Resumen</h2><ul>{"".join(f"<li>{r}</li>" for r in resumen)}</ul>
<h2>Mapa de alerta por municipio</h2>
{mapa(muni, df)}
<h2>Municipios en alerta</h2>
<table><tr><th>Alerta</th><th>Municipio</th><th>Susceptibilidad</th><th>Lluvia 30 días (mm)</th><th>Percentil</th><th>Pronóstico 3 días (mm)</th><th>Percentil</th></tr>{filas}</table>
<div class="dos">
 <div><h2>Susceptibilidad (modelo)</h2><img src="{img(SALIDAS / 'mapa_susceptibilidad.png')}" alt="Mapa de susceptibilidad a movimientos en masa de Antioquia"></div>
 <div><h2>Cómo se asigna la alerta</h2>
  <table class="matriz"><tr><th>Susceptibilidad \\ Lluvia</th>{"".join(f"<th>{l}</th>" for l in LLUVIA)}</tr>{matriz}</table>
  <p class="nota">Lluvia <i>alta</i>: percentil ≥ 75 y <i>muy alta</i>: ≥ 90, frente a la misma época del año (ERA5, 2015–2024).
  La lluvia de 30 días fija el nivel y el pronóstico de 3 días puede subirlo como máximo un nivel. La susceptibilidad del municipio es el tercil
  del % de su área en clase alta o muy alta.</p>
  <h2>Validación del modelo</h2>
  <p class="nota">Gradient boosting con validación cruzada por bloques espaciales de 15 km: AUC {gb['auc_media']} ± {gb['auc_desv']}
  (regresión logística: {lr['auc_media']}). Fuera de muestra, la clase <i>muy alta</i> ocupa el {mv['area']:.0%} del área
  y concentra el {mv['eventos']:.0%} de los eventos del inventario.</p>
  <img src="{img(SALIDAS / 'importancia_variables.png')}" alt="Importancia de las variables del modelo"></div>
</div>
<footer>Fuentes: inventario de movimientos en masa, Mapa Geológico de Colombia 2023 y fallas (Servicio Geológico Colombiano);
DEM Copernicus GLO-90 (ESA); lluvia ERA5 y pronóstico (Open-Meteo); límites municipales (DANE vía geoBoundaries).
Ejercicio de análisis con datos abiertos: no reemplaza las alertas oficiales del SGC, el IDEAM, el DAPARD ni los consejos de gestión del riesgo.</footer>
</body></html>"""


def escribir_indice():
    items = "".join(f'<li><a href="{p.name}">Boletín del {p.stem[7:17]}</a></li>'
                    for p in sorted(BOLETINES.glob("alerta-*.html"), reverse=True))
    (BOLETINES / "index.html").write_text(f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Alertas por movimientos en masa · Antioquia</title>
<style>body{{font:16px/1.6 system-ui,Segoe UI,sans-serif;color:#1d2a22;max-width:640px;margin:0 auto;padding:32px 24px;background:#fbfaf7}}
a{{color:#2b5d3a}} p{{color:#5b6a60}}</style></head><body><h1>Alertas por movimientos en masa · Antioquia</h1>
<p>Boletines semanales que cruzan la susceptibilidad del terreno con la lluvia reciente y pronosticada. No son alertas oficiales.
<a href="https://github.com/ShorlyL99/alerta-deslizamientos-antioquia">Código y método</a>.</p><ul>{items}</ul></body></html>""",
                                          encoding="utf-8")


def main():
    hoy = date.today()
    muni = gpd.read_file(DATOS / "municipios.geojson")
    susc = pd.read_csv(SALIDAS / "susceptibilidad_municipios.csv")
    met = json.loads((SALIDAS / "metricas.json").read_text(encoding="utf-8"))
    lluvia, _, info = lluvia_actual(muni, hoy)
    df = tabla_alertas(susc, lluvia)
    BOLETINES.mkdir(exist_ok=True)
    destino = BOLETINES / f"alerta-{hoy:%Y-%m-%d}.html"
    destino.write_text(html(df, muni, info, met, hoy), encoding="utf-8")
    df.drop(columns=["orden", "susc_i"]).to_csv(SALIDAS / f"alerta-{hoy:%Y-%m-%d}.csv", index=False, encoding="utf-8")
    escribir_indice()
    print(destino)
    print(df["nivel"].value_counts().to_dict())


if __name__ == "__main__":
    main()
