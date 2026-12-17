"""U-Net para segmentar deslizamientos con Landslide4Sense (Sentinel-2 + pendiente + DEM).

    python fase2/unet.py

Entrena con TrainData, elige el umbral y guarda el mejor modelo según F1 en ValidData,
y reporta la métrica final en TestData si trae máscaras. Compara con un umbral de NDVI como línea base.
Salidas: fase2/salidas/unet.pt, metricas_unet.json y curva_entrenamiento.png.
"""
import glob
import json
import time
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BASE = Path(__file__).parent
L4S, SALIDAS = BASE / "datos" / "l4s", BASE / "salidas"
CANALES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]  # B1-B9, B11, B12, pendiente, DEM (sin B10: no existe en L2A)
ROJO, NIR = 3, 7  # posiciones de B4 y B8 dentro de CANALES
EPOCAS, LOTE, LR = 40, 16, 1e-3
SEMILLA = 42


def estandarizar(x):
    """z-score por imagen y banda (x: ...×C×H×W). Hace comparables L1C/L2A y escalas distintas."""
    m = x.mean(axis=(-2, -1), keepdims=True)
    s = x.std(axis=(-2, -1), keepdims=True) + 1e-6
    return (x - m) / s


def cargar(carpeta):
    """Imágenes (N×13×128×128, float16 ya estandarizadas) y máscaras (N×128×128) de una carpeta de L4S."""
    cache = L4S / f"{carpeta}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"] if d["y"].size else None, d["ndvi"]
    imgs = sorted(glob.glob(str(L4S / carpeta / "img" / "*.h5")), key=lambda p: int(Path(p).stem.split("_")[1]))
    x = np.stack([h5py.File(p)["img"][:][..., CANALES].transpose(2, 0, 1) for p in imgs]).astype("float32")
    ndvi = (x[:, NIR] - x[:, ROJO]) / (x[:, NIR] + x[:, ROJO] + 1e-6)  # antes de estandarizar
    mascaras = [p.replace("img", "mask").replace("image_", "mask_") for p in imgs]
    y = np.stack([h5py.File(p)["mask"][:] for p in mascaras]) if Path(mascaras[0]).exists() else np.zeros(0)
    x = estandarizar(x).astype("float16")
    np.savez(cache, x=x, y=y, ndvi=ndvi.astype("float16"))
    return x, y if y.size else None, ndvi


class Parches(Dataset):  # en un módulo .py: en Windows los workers del DataLoader no ven clases de notebooks
    def __init__(self, x, y, aumentar=False):
        self.x, self.y, self.aumentar = x, y, aumentar

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = torch.from_numpy(self.x[i].astype("float32")), torch.from_numpy(self.y[i].astype("float32"))
        if self.aumentar:  # giros y volteos: los deslizamientos no tienen orientación preferida en la imagen
            k = np.random.randint(4)
            x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (0, 1))
            if np.random.rand() < 0.5:
                x, y = x.flip(2), y.flip(1)
        return x, y[None]


def bloque(entrada, salida):
    return nn.Sequential(nn.Conv2d(entrada, salida, 3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(inplace=True),
                         nn.Conv2d(salida, salida, 3, padding=1), nn.BatchNorm2d(salida), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, canales=len(CANALES), base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.bajada = nn.ModuleList([bloque(canales, c[0]), bloque(c[0], c[1]), bloque(c[1], c[2]), bloque(c[2], c[3])])
        self.fondo = bloque(c[3], c[3] * 2)
        self.subir = nn.ModuleList([nn.ConvTranspose2d(c[3] * 2, c[3], 2, 2), nn.ConvTranspose2d(c[3], c[2], 2, 2),
                                    nn.ConvTranspose2d(c[2], c[1], 2, 2), nn.ConvTranspose2d(c[1], c[0], 2, 2)])
        self.decod = nn.ModuleList([bloque(c[3] * 2, c[3]), bloque(c[2] * 2, c[2]), bloque(c[1] * 2, c[1]),
                                    bloque(c[0] * 2, c[0])])
        self.salida = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        saltos = []
        for b in self.bajada:
            x = b(x)
            saltos.append(x)
            x = F.max_pool2d(x, 2)
        x = self.fondo(x)
        for up, dec, s in zip(self.subir, self.decod, reversed(saltos)):
            x = dec(torch.cat([up(x), s], 1))
        return self.salida(x)


def perdida(logits, y):
    """BCE + Dice: el Dice compensa que solo ~2 % de los píxeles son deslizamiento."""
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice


def metricas(pred, y):
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": round(float(prec), 3), "recall": round(float(rec), 3),
            "f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 3), "iou": round(float(tp / max(tp + fp + fn, 1)), 3)}


@torch.no_grad()
def predecir(modelo, x, dispositivo, lote=64):
    modelo.eval()
    salida = []
    for i in range(0, len(x), lote):
        xb = torch.from_numpy(x[i:i + lote].astype("float32")).to(dispositivo)
        with torch.autocast(dispositivo.type, enabled=dispositivo.type == "cuda"):
            salida.append(torch.sigmoid(modelo(xb)).float().cpu().numpy()[:, 0])
    return np.concatenate(salida)


def mejor_umbral(prob, y):
    f1s = {u: metricas(prob >= u, y.astype(bool))["f1"] for u in np.arange(0.1, 0.91, 0.05).round(2)}
    u = max(f1s, key=f1s.get)
    return float(u), f1s[u]


def main():
    torch.manual_seed(SEMILLA)
    np.random.seed(SEMILLA)
    SALIDAS.mkdir(exist_ok=True)
    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xtr, ytr, _ = cargar("TrainData")
    xva, yva, ndvi_va = cargar("ValidData")
    print(f"entrenamiento {xtr.shape}, validación {xva.shape}, {dispositivo}")

    datos = DataLoader(Parches(xtr, ytr, aumentar=True), batch_size=LOTE, shuffle=True, num_workers=0, drop_last=True)
    modelo = UNet().to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, epochs=EPOCAS, steps_per_epoch=len(datos))
    escala = torch.amp.GradScaler(enabled=dispositivo.type == "cuda")
    historia, mejor = [], -1
    for epoca in range(EPOCAS):
        modelo.train()
        t, total = time.time(), 0.0
        for xb, yb in datos:
            xb, yb = xb.to(dispositivo), yb.to(dispositivo)
            with torch.autocast(dispositivo.type, enabled=dispositivo.type == "cuda"):
                loss = perdida(modelo(xb).float(), yb)
            opt.zero_grad()
            escala.scale(loss).backward()
            escala.step(opt)
            escala.update()
            sched.step()
            total += loss.item()
        f1 = metricas(predecir(modelo, xva, dispositivo) >= 0.5, yva.astype(bool))["f1"]
        historia.append({"epoca": epoca + 1, "perdida": total / len(datos), "f1_val": f1})
        if f1 > mejor:
            mejor = f1
            torch.save(modelo.state_dict(), SALIDAS / "unet.pt")
        print(f"época {epoca + 1:2d}  pérdida {total / len(datos):.3f}  F1 val {f1:.3f}  {time.time() - t:.0f}s", flush=True)

    modelo.load_state_dict(torch.load(SALIDAS / "unet.pt", map_location=dispositivo))
    prob_va = predecir(modelo, xva, dispositivo)
    umbral, _ = mejor_umbral(prob_va, yva)
    res = {"umbral": umbral, "validacion": metricas(prob_va >= umbral, yva.astype(bool))}
    # Línea base: un umbral de NDVI (suelo desnudo = deslizamiento), elegido también en validación
    u_ndvi = max(np.arange(-0.2, 0.61, 0.05), key=lambda u: metricas(ndvi_va.astype("float32") < u, yva.astype(bool))["f1"])
    res["linea_base_ndvi"] = {"umbral": round(float(u_ndvi), 2), **metricas(ndvi_va.astype("float32") < u_ndvi, yva.astype(bool))}
    xte, yte, ndvi_te = cargar("TestData")
    if yte is not None:
        res["prueba"] = metricas(predecir(modelo, xte, dispositivo) >= umbral, yte.astype(bool))
        res["linea_base_ndvi_prueba"] = metricas(ndvi_te.astype("float32") < u_ndvi, yte.astype(bool))
    res["historia"] = historia
    (SALIDAS / "metricas_unet.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "historia"}, ensure_ascii=False, indent=2))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot([h["epoca"] for h in historia], [h["f1_val"] for h in historia], color="#2b5d3a", label="F1 validación")
    ax2 = ax.twinx()
    ax2.plot([h["epoca"] for h in historia], [h["perdida"] for h in historia], color="#999", ls="--", label="Pérdida")
    ax.set_xlabel("Época"); ax.set_ylabel("F1"); ax2.set_ylabel("Pérdida")
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(SALIDAS / "curva_entrenamiento.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
