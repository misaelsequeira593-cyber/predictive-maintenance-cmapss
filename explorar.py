from pathlib import Path
import pandas as pd

carpeta = Path(__file__).parent
cols = ["motor", "ciclo", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
train = pd.read_csv(carpeta / "train_FD001.txt", sep=r"\s+", header=None, names=cols)

print(train.shape)
print(train.head())
print("Motores:", train["motor"].nunique())
print(train.groupby("motor")["ciclo"].max().describe())