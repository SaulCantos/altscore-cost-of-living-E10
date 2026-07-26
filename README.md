# AltScore Data Science Competition — Cost of Living Prediction

Solución para la [competencia de Kaggle de AltScore](https://www.kaggle.com/competitions/alt-score-data-science-competition):
predecir el **costo de vida** (0–1) por celda hexagonal H3 (resolución 8) en Quito y
Guayaquil, a partir de **340,411,133 registros de movilidad** anónimos
(`device_id`, `lat`, `lon`, `timestamp`).

## Resultados

| Métrica | Valor |
|---|---|
| CV local (5-fold) | **0.1512** |
| Kaggle Private Score | **0.15122** |
| Kaggle Public Score | 0.14762 |

- La validación cruzada predijo el score privado con exactitud de 4 decimales,
  evidencia de una metodología **sin fugas de datos**.
- El score privado se ubicaría **~#3 de 65 equipos** del leaderboard final
  (1º: 0.15024 · 2º: 0.15064 · 3º: 0.15272). *Late submission; la competencia
  cerró antes de mi participación.*

## Insight principal

**`p_noche` — la proporción de actividad nocturna — es el predictor individual más
importante del costo de vida**, por encima del volumen bruto de movilidad. Las zonas
de mayor costo concentran actividad de noche (restaurantes, ocio, vida urbana),
mientras que el "cuánta gente pasa" discrimina menos que el "a qué hora vive la zona".

## Pipeline

### 1. `explorar.py`
Inspección inicial de los tres datasets (train: 510 celdas con target; test: 511;
mobility: 340M de filas).

### 2. `agregar.py` — intensidad de movilidad (~2 min)
- Lectura del parquet por lotes de 10M de filas (PyArrow).
- Colapso de 340M de pings a coordenadas redondeadas a 4 decimales (≈11 m,
  suficiente para celdas H3 de ~460 m) → solo ~654k conversiones H3 en vez de 340M.
- Salida: `hex_features.csv` con `total_pings` y `unique_devices` para 742 celdas.

### 3. `agregar_tiempo.py` — perfil temporal
- Segunda pasada al parquet acumulando actividad por hora local (UTC-5) y fin de semana.
- Features por celda: proporciones por franja (madrugada/mañana/tarde/noche/laboral),
  proporción de fin de semana, hora pico y **entropía horaria** (qué tan repartida
  está la actividad a lo largo del día).
- Salida: `hex_tiempo.csv`.

### 4. `modelo.py` — features + LightGBM
- **Intensidad**: log de pings y dispositivos, pings por dispositivo.
- **Vecindario H3**: actividad agregada en anillos k=1 y k=2 (`h3.grid_disk`).
- **Perfil temporal** (del paso 3).
- **KNN espacial del target**: media del costo de vida de los vecinos más cercanos
  a múltiples escalas (k=3/5/10, ponderada por distancia inversa), calculada
  **out-of-fold** — dentro de cada fold solo se usan los targets del conjunto de
  entrenamiento y cada punto excluye a sí mismo — para evitar fuga del target.
- LightGBM regularizado (num_leaves=7, subsample/colsample, L1/L2) acorde a un
  train de solo 510 filas; validación cruzada 5-fold con RMSE.
- Salida: `submission.csv` (promedio de los 5 folds, recortado a [0, 1]).

## Decisiones y aprendizajes

- **Más features ≠ mejor**: agregar todo el perfil temporal de golpe empeoró la CV
  (0.162 → 0.165); la poda a las features con señal la mejoró.
- **La señal espacial domina**: las features KNN del target desplazaron a lat/lon
  crudas, y el RMSE bajó de 0.162 a 0.151.
- **Meseta real del problema**: el top-5 del leaderboard quedó entre 0.150 y 0.154 —
  con 510 filas de entrenamiento, ese es el techo práctico de la señal disponible.

## Reproducir

```bash
pip install pandas pyarrow h3 scikit-learn lightgbm
# colocar train.csv, test.csv y mobility_data.parquet en esta carpeta
python agregar.py
python agregar_tiempo.py
python modelo.py   # genera submission.csv e imprime CV + importancia de features
```

*Los datos de la competencia no se incluyen en este repositorio.*

## Stack
Python 3.12 · pandas · PyArrow · h3-py · scikit-learn · LightGBM