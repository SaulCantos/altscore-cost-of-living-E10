import pyarrow.parquet as pq
import pandas as pd
import h3
import time

PARQUET = "mobility_data.parquet"
RES = 8
BATCH = 10_000_000

ping_counts = {}      # (lat_r, lon_r) -> numero de pings
device_pairs = set()  # (device_id, lat_r, lon_r) unicos

pf = pq.ParquetFile(PARQUET)
total = pf.metadata.num_rows
print(f"Total de filas: {total:,}")

leidas = 0
t0 = time.time()

for batch in pf.iter_batches(batch_size=BATCH, columns=["device_id", "lat", "lon"]):
    df = batch.to_pandas()
    df["lat_r"] = df["lat"].round(4)
    df["lon_r"] = df["lon"].round(4)

    # pings por coordenada redondeada
    g = df.groupby(["lat_r", "lon_r"]).size()
    for (la, lo), n in g.items():
        ping_counts[(la, lo)] = ping_counts.get((la, lo), 0) + int(n)

    # pares unicos dispositivo-coordenada
    pares = df[["device_id", "lat_r", "lon_r"]].drop_duplicates()
    device_pairs.update(map(tuple, pares.itertuples(index=False, name=None)))

    leidas += len(df)
    print(f"  {leidas:,}/{total:,} filas | coords unicas: {len(ping_counts):,} | "
          f"pares dev-coord: {len(device_pairs):,} | {time.time()-t0:.0f}s")

print("\nConvirtiendo coordenadas unicas a H3...")
coords = pd.DataFrame(
    [(la, lo, n) for (la, lo), n in ping_counts.items()],
    columns=["lat", "lon", "pings"],
)
coords["hex_id"] = [h3.latlng_to_cell(la, lo, RES) for la, lo in zip(coords["lat"], coords["lon"])]

pings_por_hex = coords.groupby("hex_id")["pings"].sum().rename("total_pings")

print("Dispositivos unicos por hex...")
dev = pd.DataFrame(list(device_pairs), columns=["device_id", "lat", "lon"])
coord_a_hex = dict(zip(zip(coords["lat"], coords["lon"]), coords["hex_id"]))
dev["hex_id"] = [coord_a_hex[(la, lo)] for la, lo in zip(dev["lat"], dev["lon"])]
devs_por_hex = dev.groupby("hex_id")["device_id"].nunique().rename("unique_devices")

agg = pd.concat([pings_por_hex, devs_por_hex], axis=1).reset_index()
agg.to_csv("hex_features.csv", index=False)
print(f"\nGuardado hex_features.csv con {len(agg):,} celdas")
print(agg.head())
print(agg.describe())