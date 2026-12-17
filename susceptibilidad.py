"""Mapa de susceptibilidad a movimientos en masa de Antioquia (se corre una vez, después de descargar.py).

    python susceptibilidad.py

Variables: elevación, pendiente, orientación, curvatura, relieve local, distancia a fallas y litología.
Etiquetas: inventario de movimientos en masa del SGC. Modelo: gradient boosting, validado con bloques
espaciales de 15 km y comparado con una regresión logística.
Salidas en salidas/: susceptibilidad.tif (clase 1-5), susceptibilidad_municipios.csv, metricas.json y figuras.
"""
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

BASE = Path(__file__).parent
DATOS, SALIDAS = BASE / "datos", BASE / "salidas"
LITOLOGIAS = ["Depósitos cuaternarios", "Coluviones y abanicos", "Sedimentarias", "Plutónicas", "Metamórficas",
              "Volcánicas y volcanoclásticas"]
CLASES = ["Muy baja", "Baja", "Media", "Alta", "Muy alta"]
CORTES = [0.40, 0.70, 0.85, 0.95]  # percentiles del área de Antioquia que separan las 5 clases
BLOQUE_M = 15_000
SEMILLA = 42


def litologia(simbolo):
    """Grupo litológico a partir del símbolo cronoestratigráfico del SGC (p. ej. 'K2-Pi', 'Q-ca')."""
    s = str(simbolo).strip()
    sufijo = s.split("-")[-1] if "-" in s else ""
    if s.startswith("Q"):
        return 1 if sufijo.startswith("ca") else 0
    return {"S": 2, "P": 3, "M": 4, "V": 5}.get(sufijo[:1], -1)


def variables(dem, perfil, fallas, geologia):
    res = perfil["transform"].a
    z = np.where(dem.mask, np.nan, dem.data).astype("float32")
    relleno = np.where(np.isnan(z), np.nanmean(z), z)  # evita que los bordes contaminen los filtros
    dzdy, dzdx = np.gradient(relleno, res)
    pend = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    orient = np.arctan2(-dzdx, dzdy)
    curv = ndimage.laplace(relleno) / res**2 * 100
    relieve = ndimage.maximum_filter(relleno, 7) - ndimage.minimum_filter(relleno, 7)
    forma = dem.shape
    lineas = rasterize(((g, 1) for g in fallas.geometry), forma, transform=perfil["transform"], all_touched=True)
    dist = ndimage.distance_transform_edt(lineas == 0) * res / 1000
    lito = rasterize(((g, c) for g, c in zip(geologia.geometry, geologia["lito"]) if c >= 0), forma,
                     transform=perfil["transform"], fill=-1, dtype="int16")
    return {"elevacion": z, "pendiente": pend, "orient_sen": np.sin(orient), "orient_cos": np.cos(orient),
            "curvatura": curv, "relieve_local": relieve, "dist_fallas_km": dist, "litologia": lito}


def main():
    SALIDAS.mkdir(exist_ok=True)
    with rasterio.open(DATOS / "dem_90m.tif") as src:
        dem, perfil = src.read(1, masked=True), src.profile
    crs = perfil["crs"]
    muni = gpd.read_file(DATOS / "municipios.geojson").to_crs(crs)
    inv = gpd.read_file(DATOS / "inventario.geojson").to_crs(crs)
    inv = inv[inv.within(muni.union_all())]
    fallas = gpd.read_file(DATOS / "fallas.geojson").to_crs(crs)
    geo = gpd.read_file(DATOS / "geologia.geojson").to_crs(crs)
    geo["lito"] = geo["SimboloUC"].map(litologia)

    X = variables(dem, perfil, fallas, geo)
    nombres = list(X)
    dentro = rasterize(((g, 1) for g in muni.geometry), dem.shape, transform=perfil["transform"]) == 1
    valido = dentro & ~dem.mask & (X["litologia"] >= 0)

    # Muestras: píxeles con evento (positivos) y píxeles a más de 500 m de cualquier evento (negativos)
    filas, cols = rasterio.transform.rowcol(perfil["transform"], inv.geometry.x, inv.geometry.y)
    pos = np.zeros(dem.shape, bool)
    pos[np.array(filas), np.array(cols)] = True
    pos &= valido
    lejos = ndimage.distance_transform_edt(~pos) * perfil["transform"].a > 500
    rng = np.random.default_rng(SEMILLA)
    candidatos = np.flatnonzero(valido & lejos)
    neg_idx = rng.choice(candidatos, size=5 * pos.sum(), replace=False)
    idx = np.concatenate([np.flatnonzero(pos), neg_idx])
    y = np.r_[np.ones(pos.sum()), np.zeros(len(neg_idx))]
    df = pd.DataFrame({n: X[n].ravel()[idx] for n in nombres})
    r, c = np.unravel_index(idx, dem.shape)
    xs, ys = rasterio.transform.xy(perfil["transform"], r, c)
    grupos = (np.array(xs) // BLOQUE_M).astype(int) * 10_000 + (np.array(ys) // BLOQUE_M).astype(int)

    numericas = [n for n in nombres if n != "litologia"]
    modelos = {
        "Gradient boosting": lambda: HistGradientBoostingClassifier(
            categorical_features=[nombres.index("litologia")], class_weight="balanced", max_iter=300,
            learning_rate=0.05, l2_regularization=1.0, random_state=SEMILLA),
        "Regresión logística": lambda: make_pipeline(
            ColumnTransformer([("num", StandardScaler(), numericas),
                               ("lito", OneHotEncoder(handle_unknown="ignore"), ["litologia"])]),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
    }
    metricas, importancias = {}, []
    oof = np.zeros(len(y))  # probabilidades fuera de muestra (bloque no visto en el entrenamiento)
    for nombre, crear in modelos.items():
        aucs = []
        for tr, te in GroupKFold(5).split(df, y, grupos):
            m = crear().fit(df.iloc[tr], y[tr])
            p_te = m.predict_proba(df.iloc[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p_te))
            if nombre == "Gradient boosting":
                oof[te] = p_te
                pi = permutation_importance(m, df.iloc[te], y[te], scoring="roc_auc", n_repeats=5,
                                            random_state=SEMILLA)
                importancias.append(pi.importances_mean)
        metricas[nombre] = {"auc_media": round(float(np.mean(aucs)), 3), "auc_desv": round(float(np.std(aucs)), 3)}
        print(nombre, metricas[nombre])

    # Modelo final con todos los datos y predicción sobre toda Antioquia
    final = modelos["Gradient boosting"]().fit(df, y)
    prob = np.full(dem.shape, np.nan, "float32")
    vidx = np.flatnonzero(valido)
    for lote in np.array_split(vidx, 20):
        prob.ravel()[lote] = final.predict_proba(pd.DataFrame({n: X[n].ravel()[lote] for n in nombres}))[:, 1]
    cortes = np.nanquantile(prob, CORTES)
    clase = np.where(valido, np.digitize(prob, cortes) + 1, 0).astype("uint8")

    # Tasa de predicción fuera de muestra: los negativos son píxeles al azar, así que sus percentiles
    # aproximan el área; se mide qué parte de los eventos (de bloques no vistos) cae en cada clase.
    cortes_oof = np.quantile(oof[y == 0], CORTES)
    en_clase = np.digitize(oof[y == 1], cortes_oof) + 1
    area = np.diff(np.r_[0, CORTES, 1])
    eventos = np.bincount(en_clase, minlength=6)[1:] / len(en_clase)
    metricas["clases"] = {c: {"area": round(float(a), 3), "eventos": round(float(e), 3)}
                          for c, a, e in zip(CLASES, area, eventos)}
    metricas["n_eventos"], metricas["n_negativos"] = int(pos.sum()), int(len(neg_idx))
    metricas["importancia_auc"] = dict(sorted(zip(nombres, np.mean(importancias, 0).round(4).tolist()),
                                              key=lambda kv: -kv[1]))
    (SALIDAS / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")

    with rasterio.open(SALIDAS / "susceptibilidad.tif", "w", **(perfil | {"dtype": "uint8", "nodata": 0})) as o:
        o.write(clase, 1)

    # Resumen por municipio: % del área en susceptibilidad alta o muy alta
    filas_m = []
    for _, m in muni.iterrows():
        msk = rasterize([(m.geometry, 1)], dem.shape, transform=perfil["transform"]) == 1
        cl = clase[msk & valido]
        filas_m.append({"municipio": m["municipio"], "shapeID": m["shapeID"],
                        "pct_alta_muy_alta": round(float((cl >= 4).mean() * 100), 1) if cl.size else np.nan})
    pd.DataFrame(filas_m).sort_values("pct_alta_muy_alta", ascending=False).to_csv(
        SALIDAS / "susceptibilidad_municipios.csv", index=False, encoding="utf-8")

    figuras(clase, perfil, muni, inv, metricas)
    print(json.dumps(metricas["clases"], ensure_ascii=False))


def figuras(clase, perfil, muni, inv, metricas):
    colores = ["#1a9850", "#a6d96a", "#fee08b", "#f46d43", "#a50026"]
    cmap = matplotlib.colors.ListedColormap(colores)
    t = perfil["transform"]
    ext = [t.c, t.c + t.a * clase.shape[1], t.f + t.e * clase.shape[0], t.f]
    fig, ax = plt.subplots(figsize=(7, 8))
    ax.imshow(np.ma.masked_equal(clase, 0), cmap=cmap, vmin=0.5, vmax=5.5, extent=ext, interpolation="nearest")
    muni.boundary.plot(ax=ax, color="#444", lw=0.25)
    inv.plot(ax=ax, color="black", markersize=2, label="Inventario SGC")
    ax.legend(handles=[matplotlib.patches.Patch(color=c, label=n) for c, n in zip(colores, CLASES)]
              + [plt.Line2D([], [], marker="o", ls="", color="black", ms=3, label="Movimientos en masa (SGC)")],
              loc="lower left", fontsize=8, frameon=True)
    ax.set_title("Susceptibilidad a movimientos en masa · Antioquia", fontsize=12)
    ax.set_axis_off()
    fig.savefig(SALIDAS / "mapa_susceptibilidad.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    imp = metricas["importancia_auc"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.barh(list(imp)[::-1], list(imp.values())[::-1], color="#2b5d3a")
    ax.set_xlabel("Caída del AUC al permutar la variable")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(SALIDAS / "importancia_variables.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
