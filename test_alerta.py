"""Pruebas rápidas de la lógica de alerta y de percentiles: python test_alerta.py"""
import numpy as np
import pandas as pd

from alerta import clase_lluvia, nivel, tabla_alertas
from lluvia import percentil
from susceptibilidad import litologia

assert [clase_lluvia(p) for p in (50, 75, 89, 90, 100)] == [0, 1, 1, 2, 2]
assert nivel(0, 50, 50) == "Verde" and nivel(0, 95, 10) == "Amarilla"
assert nivel(2, 80, 10) == "Naranja" and nivel(2, 95, 10) == "Roja"
assert nivel(2, 10, 92) == "Amarilla"  # el pronóstico solo sube un nivel (Verde -> Amarilla, no Roja)
assert nivel(2, 80, 92) == "Roja" and nivel(1, 76, 91) == "Naranja"  # con lluvia caída alta sí llega

assert [litologia(s) for s in ("Q-al", "Q-ca", "k2k6-Sm", "K2-Pi", "T-Mbg", "N2Q1-VCc", "J3K1?-Mbg", "")] == \
       [0, 1, 2, 3, 4, 5, 4, -1]

# Percentil: con 1 mm diario, una suma de 30 días de 30 mm no supera a ninguna muestra y 31 mm las supera todas
fechas = pd.date_range("2015-01-01", "2024-12-31")
clima = pd.DataFrame({"fecha": fechas, "punto": 0, "mm": 1.0})
assert percentil(clima, 0, 30, "2026-06-15", 30) == 0 and percentil(clima, 0, 30, "2026-06-15", 31) == 100
# La ventana de ±15 días cruza el fin de año sin romperse
assert percentil(clima, 0, 30, "2026-01-05", 31) == 100

susc = pd.DataFrame({"municipio": list("abcdef"), "shapeID": list("abcdef"), "pct_alta_muy_alta": [1, 2, 10, 20, 50, 60]})
ll = pd.DataFrame({"municipio": list("abcdef"), "shapeID": list("abcdef"), "punto": 0, "lluvia_30d_mm": 100,
                   "pct_30d": [95, 10, 80, 95, 80, 95], "pronostico_3d_mm": 5, "pct_3d": 10})
t = tabla_alertas(susc, ll).set_index("municipio")
assert t.loc["a", "nivel"] == "Amarilla" and t.loc["d", "nivel"] == "Naranja" and t.loc["f", "nivel"] == "Roja"
assert t["nivel"].iloc[0] == "Roja", "las alertas más graves van primero"
print("ok")
