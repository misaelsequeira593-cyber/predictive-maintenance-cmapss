# Engine Failure Predictor

Predicción de la vida útil restante (RUL, *Remaining Useful Life*) de motores turbofan con el dataset **NASA C-MAPSS (FD001)**. El proyecto compara un modelo base de Random Forest con variables de ventana móvil contra una red LSTM en PyTorch.

![Resultados de la LSTM](resultados_lstm.png)

## ¿De qué trata?

Cada motor del dataset se observa ciclo a ciclo, con 21 sensores, hasta que falla. El objetivo es estimar cuántos ciclos de funcionamiento le quedan a un motor antes de necesitar mantenimiento, a partir de lo que han registrado sus sensores hasta ahora.

## Datos

- **Dataset:** NASA C-MAPSS, subconjunto **FD001** (una condición de operación y un tipo de fallo).
- **Tamaño:** 100 motores de entrenamiento (20 631 filas) y 100 de prueba.
- **Descarga:** <https://data.nasa.gov/docs/legacy/CMAPSSData.zip>

Los datos **no están incluidos** en el repositorio. Descomprime el ZIP y copia `train_FD001.txt`, `test_FD001.txt` y `RUL_FD001.txt` en la carpeta del proyecto.

## Metodología

1. **Exploración:** 7 de los 21 sensores no varían (`s1`, `s5`, `s6`, `s10`, `s16`, `s18`, `s19`) y se descartan. Quedan 14.
2. **Objetivo:** RUL = ciclo máximo del motor − ciclo actual, limitado a 125 (convención habitual en C-MAPSS: con el motor sano, los sensores casi no distinguen cuánta vida le queda).
3. **Modelo base:** Random Forest con los sensores, más la media y la desviación móvil de cada uno en una ventana de 40 ciclos.
4. **LSTM:** 2 capas, 64 neuronas, *dropout* de 0.2, ventanas de 30 ciclos, sensores normalizados con las estadísticas del entrenamiento. Se guarda el estado de la época con mejor validación.
5. **Validación:** siempre por motor (nunca por filas) para evitar fuga de datos.

## Resultados (conjunto de test, FD001)

| Modelo | RMSE (ciclos) | Score NASA |
|---|---|---|
| Random Forest + ventanas móviles | 17.24 | 820 |
| **LSTM** | **14.14** | **362** |

Más bajo es mejor en ambas métricas. El score NASA penaliza más sobrestimar la vida restante (error peligroso en mantenimiento) que subestimarla.

## Estructura

```
.
├── explorar.py       # carga y resumen de los datos
├── Grafica.py        # gráficas de sensores frente al RUL
├── Modelo_base.py    # Random Forest inicial
├── ventanas.py       # comparación de tamaños de ventana móvil
├── evaluar_test.py   # evaluación final del Random Forest en test
├── lstm.py           # LSTM, evaluación y gráficas de resultados
└── requirements.txt
```

## Cómo ejecutarlo

```bash
python -m venv venv
venv\Scripts\activate          # en Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python lstm.py
```

`requirements.txt`:

```
pandas
numpy
scikit-learn
matplotlib
torch
```

## Limitaciones

- Solo se usa **FD001**; FD002 a FD004 (varias condiciones de operación y modos de fallo) son más difíciles.
- Los resultados proceden de una única ejecución con una semilla fija. Con solo 100 motores de prueba, diferencias de uno o dos ciclos pueden ser ruido.
- La LSTM sobreajusta pronto (mejor época hacia la 9), por lo que se guarda el mejor punto de validación.
- El RUL real del test también se limita a 125 al evaluar.

## Próximos pasos

- Promediar varias redes entrenadas con distintas semillas.
- Probar otras ventanas, más neuronas o arquitecturas (GRU, CNN 1D).
- Extender el análisis a FD002–FD004.

## Referencias

- A. Saxena y K. Goebel (2008). *Turbofan Engine Degradation Simulation Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center.
- A. Saxena, K. Goebel, D. Simon y N. Eklund (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, PHM08.
