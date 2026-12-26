from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

carpeta = Path(__file__).parent
cols = ["motor", "ciclo", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
utiles = [f"s{i}" for i in [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]]

def leer(nombre):
    return pd.read_csv(carpeta / nombre, sep=r"\s+", header=None, names=cols)

def variables(df, ventana=40):
    rolling = df.groupby("motor")[utiles].rolling(ventana, min_periods=1)
    media = rolling.mean().reset_index(level=0, drop=True)
    desv = rolling.std().reset_index(level=0, drop=True).fillna(0)
    return pd.concat([df[utiles], media.add_suffix("_media"),
                    desv.add_suffix("_desv")], axis=1)

train, test = leer("train_FD001.txt"), leer("test_FD001.txt")
y = (train.groupby("motor")["ciclo"].transform("max") - train["ciclo"]).clip(upper=125)


modelo = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                            random_state=42, n_jobs=-1)
modelo.fit(variables(train), y)

ultimos = test.groupby("motor").tail(1).index
pred = modelo.predict(variables(test).loc[ultimos])
real = pd.read_csv(carpeta / "RUL_FD001.txt", header=None)[0].clip(upper=125).to_numpy()

d = pred - real
score = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum()
print(f"RMSE en test: {mean_squared_error(real, pred) ** 0.5:.2f}")
print(f"Score NASA: {score:.0f}")