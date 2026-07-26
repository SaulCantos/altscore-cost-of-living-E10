import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import h3
import time

PARQUET = "mobility_data.parquet"
RES = 8
BATCH = 10_000_000
TZ_OFFSET = -5 * 3600  # Ecuador UTC-5

# acumulador: (lat_r, lon_r) -> vector de 24 horas + fin de semana
counts = {}

pf = pq.ParquetFile(PARQUET)
total = pf.metadata.num_rows
t0 = time.time()
leidas = 0

for batch in pf.iter_batches(batch_size=BATCH, columns=["lat", "lon", "timestamp"]):
    df = batch.to_pandas()
    ts = df["timestamp"].values + TZ_OFFSET
    hora = ((ts // 3600) % 24).astype(np.int8)
    dia = ((ts // 86400) + 4) % 7          # 1970-01-01 fue jueves (=3); +4 -> 0=lunes
    finde = (dia >= 5).astype(np.int8)

    key = pd.DataFrame({
        "lat_r": df["lat"].round(4),
        "lon_r": df["lon"].round(4),
        "hora": hora,
        "finde": finde,
    })
    g = key.groupby(["lat_r", "lon_r", "hora", "finde"]).size()
    for (la, lo, h, f), n in g.items():
        k = (la, lo)
        if k not in counts:
            counts[k] = np.zeros(26, dtype=np.int64)  # 24 horas + [24]=finde + [25]=total
        counts[k][h] += n
        counts[k][25] += n
        if f:
            counts[k][24] += n

    leidas += len(df)
    print(f"  {leidas:,}/{total:,} | coords: {len(counts):,} | {time.time()-t0:.0f}s")

print("Agregando por hex...")
hex_acc = {}
for (la, lo), vec in counts.items():
    hx = h3.latlng_to_cell(la, lo, RES)
    if hx not in hex_acc:
        hex_acc[hx] = np.zeros(26, dtype=np.int64)
    hex_acc[hx] += vec

rows = []
for hx, v in hex_acc.items():
    tot = max(v[25], 1)
    row = {"hex_id": hx}
    # proporcion de actividad por franja
    row["p_madrugada"] = v[0:6].sum() / tot     # 00-06
    row["p_manana"] = v[6:12].sum() / tot       # 06-12
    row["p_tarde"] = v[12:18].sum() / tot       # 12-18
    row["p_noche"] = v[18:24].sum() / tot       # 18-24
    row["p_laboral"] = v[9:18].sum() / tot      # 09-18
    row["p_finde"] = v[24] / tot
    # hora pico y concentracion
    horas = v[0:24].astype(float)
    row["hora_pico"] = int(horas.argmax())
    p = horas / max(horas.sum(), 1)
    p = np.where(p > 0, p, 1e-12)
    row["entropia_horaria"] = float(-(p * np.log(p)).sum())  # alta = actividad pareja todo el dia
    rows.append(row)

out = pd.DataFrame(rows)
out.to_csv("hex_tiempo.csv", index=False)
print(f"Guardado hex_tiempo.csv con {len(out)} celdas")
print(out.describe())