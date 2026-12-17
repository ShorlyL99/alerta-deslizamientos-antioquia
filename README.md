# Alerta semanal por movimientos en masa · Antioquia

Boletín semanal que asigna a cada uno de los 125 municipios de Antioquia un nivel de alerta (verde, amarilla, naranja o roja) por deslizamientos y otros movimientos en masa. Cruza dos cosas:

1. **Susceptibilidad del terreno:** un modelo de machine learning entrenado con el inventario de movimientos en masa del Servicio Geológico Colombiano (SGC), el relieve y la geología.
2. **Lluvia:** la acumulada en los últimos 30 días y la pronosticada para los próximos 3, comparadas con lo normal para esa época del año.

Es el tipo de producto que preparan las áreas de gestión del riesgo, las concesiones viales y las empresas con infraestructura en ladera.

**Ver los boletines:** [shorlyl99.github.io/alerta-deslizamientos-antioquia/boletines/](https://shorlyl99.github.io/alerta-deslizamientos-antioquia/boletines/)

![Mapa de susceptibilidad a movimientos en masa de Antioquia](salidas/mapa_susceptibilidad.png)

## Boletín del 16 de diciembre de 2026

- **0 municipios en rojo, 4 en naranja, 36 en amarillo y 85 en verde.**
- En naranja quedaron Heliconia, Armenia, Pueblorrico y Sabanalarga: tienen susceptibilidad alta y ya acumulan lluvia alta para la época (percentil 79 a 80).
- 29 de los municipios en amarillo lo están por el pronóstico. En el oriente se esperan hasta 32 mm en 3 días, cuando lo normal en diciembre son unos 6 mm.

## Método

### 1. Susceptibilidad ([`susceptibilidad.py`](susceptibilidad.py))

| | |
|---|---|
| Etiquetas | 698 movimientos en masa del inventario del SGC dentro de Antioquia (deslizamientos, caídas, flujos y reptación) y 3.490 píxeles de fondo elegidos al azar, a más de 500 m de cualquier evento |
| Variables | Elevación, pendiente, orientación, curvatura y relieve local (DEM Copernicus a 90 m); distancia a fallas; litología |
| Litología | Las unidades del Mapa Geológico de Colombia 2023 se agrupan en 6 clases según su símbolo: depósitos cuaternarios, coluviones y abanicos, sedimentarias, plutónicas, metamórficas y volcánicas. Las 96 unidades sueltas sobreajustarían el modelo con tan pocos eventos |
| Modelo | Gradient boosting (`HistGradientBoostingClassifier`) con la litología como variable categórica, comparado con una regresión logística |
| Validación | Validación cruzada con bloques espaciales de 15 km (`GroupKFold`), para que el modelo no se evalúe con eventos vecinos de los que usó al entrenar |

**Resultados de la validación**

| Modelo | AUC (bloques espaciales) |
|---|---|
| Gradient boosting | **0,68 ± 0,04** |
| Regresión logística | 0,63 ± 0,06 |

Medido fuera de muestra, las clases alta y muy alta ocupan el 15 % del área y concentran el 30 % de los eventos. La clase muy alta ocupa el 5 % del área y concentra el 11 %, el doble de lo esperado al azar.

> Una primera versión reportaba que el 94 % de los eventos caía en la clase muy alta. Ese número se calculaba con los mismos puntos usados para entrenar el modelo final, así que no medía nada. Lo reemplacé por la tasa fuera de muestra.

![Importancia de las variables](salidas/importancia_variables.png)

Las variables que más pesan son la elevación, la pendiente y el relieve local. Que la elevación quede primera es una señal de alerta, no solo de física: el inventario se levantó sobre todo cerca de vías y poblaciones, y eso puede estar marcando dónde se registran los eventos más que dónde ocurren.

### 2. Lluvia ([`lluvia.py`](lluvia.py))

- **Climatología:** lluvia diaria ERA5 de 2015 a 2024 en una malla de 0,5° (31 puntos), descargada de Open-Meteo. Cada municipio usa el punto más cercano.
- **Lluvia antecedente:** suma de los últimos 30 días con ERA5 disponible (unos 6 días de rezago).
- **Pronóstico:** suma de los próximos 3 días.
- Cada suma se convierte en percentil frente a las sumas de igual duración que terminan en la misma época del año (±15 días) en la climatología.

### 3. Nivel de alerta ([`alerta.py`](alerta.py))

| Susceptibilidad \ Lluvia | Normal | Alta (≥ p75) | Muy alta (≥ p90) |
|---|---|---|---|
| **Baja** | Verde | Verde | Amarilla |
| **Media** | Verde | Amarilla | Naranja |
| **Alta** | Verde | Naranja | Roja |

- La susceptibilidad del municipio es el tercil del porcentaje de su área en clase alta o muy alta.
- La lluvia de 30 días fija el nivel. El pronóstico de 3 días puede subirlo **como máximo un nivel**, porque el modelo de pronóstico da más lluvia que ERA5 y su percentil tiende a salir inflado.

## Uso

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # en Linux o macOS: .venv/bin/pip
.venv/Scripts/python descargar.py          # una vez: municipios, inventario, geología, fallas y DEM (unos 85 MB)
.venv/Scripts/python susceptibilidad.py    # una vez: entrena, valida y guarda el mapa en salidas/
.venv/Scripts/python alerta.py             # cada semana: baja la lluvia y escribe el boletín en boletines/
.venv/Scripts/python test_alerta.py        # pruebas de la lógica de alerta y de percentiles
```

La primera vez que corre `alerta.py`, descarga la climatología ERA5 (unos 50 segundos) y la guarda en `datos/`.

## Estructura

```
descargar.py           insumos fijos desde los servicios ArcGIS del SGC, geoBoundaries y AWS
susceptibilidad.py     variables, modelo, validación espacial, mapa y resumen por municipio
lluvia.py              climatología, lluvia antecedente y pronóstico (Open-Meteo)
alerta.py              matriz de alerta y boletín HTML
test_alerta.py         pruebas
salidas/               mapa de susceptibilidad (GeoTIFF y PNG), métricas y tablas por municipio
boletines/             boletines HTML e índice, publicados con GitHub Pages
```

## Limitaciones

- **No hay validación temporal de las alertas.** El inventario del SGC no trae fechas, así que no se puede comprobar si las alertas de una semana coincidieron con eventos reales. Es la mejora más importante pendiente.
- **Sesgo del inventario:** se registran más eventos cerca de vías y poblaciones. Por eso el modelo aprende en parte dónde se observa, no solo dónde ocurre.
- **Lluvia de baja resolución:** ERA5 tiene unos 28 km de resolución y suaviza los aguaceros de montaña. CHIRPS (5 km) sería mejor, pero su servidor público no permitió descargar la climatología en un tiempo razonable.
- **Pronóstico y climatología vienen de modelos distintos,** por eso el pronóstico solo puede subir un nivel.
- Es un ejercicio de análisis con datos abiertos y **no reemplaza las alertas oficiales** del SGC, el IDEAM, el DAPARD ni los consejos municipales de gestión del riesgo.

## Próximos pasos

- **Fase 2:** un modelo de deep learning (U-Net) que detecta deslizamientos nuevos en imágenes Sentinel‑2, entrenado con Landslide4Sense y aplicado a eventos en Antioquia.
- Validar las alertas con eventos fechados, por ejemplo de los reportes de emergencias de la UNGRD.
- Agregar cobertura vegetal (NDVI), distancia a ríos y vías, y lluvia media anual como variables.
- Usar CHIRPS mediante Google Earth Engine.

## Fuentes de los datos

- Servicio Geológico Colombiano: inventario de movimientos en masa, Mapa Geológico de Colombia 2023 y fallas (servicios ArcGIS públicos, CC BY 4.0).
- Copernicus DEM GLO-90 (ESA), desde AWS Open Data.
- Lluvia ERA5 (ECMWF) y pronóstico, vía [Open-Meteo](https://open-meteo.com) (CC BY 4.0).
- Límites municipales del DANE, vía [geoBoundaries](https://www.geoboundaries.org) (CC BY 4.0).

---
Autoría: Shorly López Pérez, ingeniería geológica y maestría en Ingeniería Analítica (Universidad Nacional de Colombia).
