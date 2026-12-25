from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

carpeta = Path(__file__).parent
cols = ["motor", "ciclo", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
train = pd.read_csv(carpeta / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
train["RUL"] = train.groupby("motor")["ciclo"].transform("max") - train["ciclo"]

sensores = [f"s{i}" for i in range(1, 22)]
constantes = [s for s in sensores if train[s].std() < 0.01]
utiles = [s for s in sensores if s not in constantes]
print("Sin variación útil:", constantes)
print("Útiles:", utiles)

filas = (len(utiles) + 2) // 3
fig, ejes = plt.subplots(filas, 3, figsize=(15, 2.5 * filas), squeeze=False)

for eje, sensor in zip(ejes.flat, utiles):
    for motor in [1, 2, 3, 4, 5]:
        datos = train[train["motor"] == motor]
        eje.plot(datos["RUL"], datos[sensor], linewidth=0.8)
    eje.set_title(sensor)
    eje.invert_xaxis()  # el fallo (RUL = 0) queda a la derecha

for eje in ejes.flat[len(utiles):]:
    eje.axis("off")

plt.tight_layout()
plt.savefig(carpeta / "sensores.png", dpi=120)
plt.show()
