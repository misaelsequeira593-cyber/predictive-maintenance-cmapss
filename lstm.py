# Entre las muchas bases de datos que la NASA ha publicado, hay una que contiene información sobre motores de turbina de gas. La base de datos contiene información sobre 100 motores, cada uno con un número variable de ciclos de operación. Cada ciclo tiene 21 sensores y 3 variables operacionales. El objetivo es predecir el Remaining Useful Life (RUL) de cada motor.
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#1e1e2e",
    "axes.facecolor": "#252536",
    "axes.edgecolor": "#555570",
    "grid.color": "#3a3a50",
    "axes.grid": True,
    "axes.prop_cycle": plt.cycler(color=["#4fc3f7", "#ff7043", "#81c784", "#ffd54f"]),
})

torch.manual_seed(42)
np.random.seed(42)

carpeta = Path(__file__).parent
cols = ["motor", "ciclo", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
utiles = [f"s{i}" for i in [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]]
VENT = 30

def leer(nombre):
    return pd.read_csv(carpeta / nombre, sep=r"\s+", header=None, names=cols)

train, test = leer("train_FD001.txt"), leer("test_FD001.txt")
train["RUL"] = (train.groupby("motor")["ciclo"].transform("max") - train["ciclo"]).clip(upper=125)

media, desv = train[utiles].mean(), train[utiles].std()
train[utiles] = (train[utiles] - media) / desv
test[utiles] = (test[utiles] - media) / desv

def ventanas(df):
    X, y = [], []
    for _, g in df.groupby("motor"):
        datos = g[utiles].to_numpy(dtype=np.float32)
        rul = g["RUL"].to_numpy(dtype=np.float32)
        for fin in range(VENT, len(g) + 1):
            X.append(datos[fin - VENT:fin])
            y.append(rul[fin - 1])
    return torch.tensor(np.array(X)), torch.tensor(np.array(y)) / 125

#Permutamos 20 motores y entrenamos los 80 restantes para la validadcion de 20 para evaluar y evitar el sobreajuste
motores = np.random.permutation(train["motor"].unique())
X_tr, y_tr = ventanas(train[train["motor"].isin(motores[20:])])
X_va, y_va = ventanas(train[train["motor"].isin(motores[:20])])


X_te = torch.tensor(np.array([g[utiles].to_numpy(dtype=np.float32)[-VENT:]
                            for _, g in test.groupby("motor")]))
y_te = pd.read_csv(carpeta / "RUL_FD001.txt", header=None)[0].clip(upper=125).to_numpy()

class Red(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lstm = nn.LSTM(n, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.salida = nn.Linear(64, 1)
    def forward(self, x):
        o, _ = self.lstm(x)
        return self.salida(o[:, -1]).squeeze(-1)

red = Red(len(utiles))
opt = torch.optim.Adam(red.parameters(), lr=1e-3, weight_decay=1e-4)
perdida = nn.MSELoss()

def predecir(X):
    red.eval()
    with torch.no_grad():
        return red(X).numpy() * 125

historial = []
mejor, mejor_estado = 1e9, None
for epoca in range(1, 10):
    red.train()
    orden = torch.randperm(len(X_tr))
    for i in range(0, len(orden), 256):
        idx = orden[i:i + 256]
        opt.zero_grad()
        perdida(red(X_tr[idx]), y_tr[idx]).backward()
        opt.step()
    rmse_va = float(np.sqrt(np.mean((predecir(X_va) - y_va.numpy() * 125) ** 2)))
    if rmse_va < mejor:
        historial.append(rmse_va)
        mejor = rmse_va
        mejor_estado = {k: v.clone() for k, v in red.state_dict().items()}
    print(f"Época {epoca}: RMSE validación = {rmse_va:.2f}")

red.load_state_dict(mejor_estado)
pred = predecir(X_te)
d = pred - y_te
score = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum()
print(f"\nMejor validación: {mejor:.2f}")
print(f"RMSE en test: {np.sqrt(np.mean(d ** 2)):.2f}")
print(f"Score NASA: {score:.0f}")

fig, ejes = plt.subplots(1, 3, figsize=(17, 4.8))

# 1. Curva de validación por época
epocas = range(1, len(historial) + 1)
mejor_epoca = int(np.argmin(historial)) + 1
ejes[0].plot(epocas, historial)
ejes[0].axvline(mejor_epoca, color="#ff7043", linestyle="--", label=f"Mejor época: {mejor_epoca}")
ejes[0].set_title("RMSE de validación por época")
ejes[0].set_xlabel("Época")
ejes[0].set_ylabel("RMSE (ciclos)")
ejes[0].legend()

# 2. RUL predicho vs real en el test
ejes[1].scatter(y_te, pred, s=22, alpha=0.8, color="#4fc3f7")
ejes[1].plot([0, 125], [0, 125], color="#ff7043", linestyle="--", label="Predicción perfecta")
ejes[1].set_title("Test: predicho vs real")
ejes[1].set_xlabel("RUL real (ciclos)")
ejes[1].set_ylabel("RUL predicho (ciclos)")
ejes[1].legend()

# 3. Error por motor, ordenado por RUL real
orden = np.argsort(y_te)
colores = ["#ff7043" if e > 0 else "#4fc3f7" for e in d[orden]]
ejes[2].bar(range(len(d)), d[orden], color=colores)
ejes[2].axhline(0, color="black", linewidth=0.8)
ejes[2].set_title("Error por motor (rojo = sobreestima)")
ejes[2].set_xlabel("Motores, de menor a mayor RUL real")
ejes[2].set_ylabel("Predicho − real (ciclos)")

plt.tight_layout()
plt.savefig(carpeta / "resultados_lstm.png", dpi=120)
plt.show() 