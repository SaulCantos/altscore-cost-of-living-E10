import pandas as pd
import numpy as np
import h3
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.neighbors import NearestNeighbors

# ---------- Cargar ----------
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
feats = pd.read_csv("hex_features.csv")
tiempo = pd.read_csv("hex_tiempo.csv")

fmap = feats.set_index("hex_id").to_dict("index")


def vecinos_stats(hex_id, k):
    """Suma de pings y devices en el anillo k (sin incluir la celda)."""
    anillo = set(h3.grid_disk(hex_id, k)) - {hex_id}
    p = d = 0
    n = 0
    for hx in anillo:
        if hx in fmap:
            p += fmap[hx]["total_pings"]
            d += fmap[hx]["unique_devices"]
            n += 1
    return p, d, n


def construir_features(df):
    df = df.merge(feats, on="hex_id", how="left")    # pings y devices
    df = df.merge(tiempo, on="hex_id", how="left")   # features temporales
    df["total_pings"] = df["total_pings"].fillna(0)
    df["unique_devices"] = df["unique_devices"].fillna(0)

    df["log_pings"] = np.log1p(df["total_pings"])
    df["log_devices"] = np.log1p(df["unique_devices"])
    df["pings_por_device"] = df["total_pings"] / df["unique_devices"].clip(lower=1)

    lats, lons = [], []
    v1p, v1d, v1n, v2p, v2d = [], [], [], [], []
    for hx in df["hex_id"]:
        la, lo = h3.cell_to_latlng(hx)
        lats.append(la); lons.append(lo)
        p1, d1, n1 = vecinos_stats(hx, 1)
        p2, d2, _ = vecinos_stats(hx, 2)
        v1p.append(p1); v1d.append(d1); v1n.append(n1)
        v2p.append(p2); v2d.append(d2)

    df["lat"] = lats
    df["lon"] = lons
    df["log_pings_v1"] = np.log1p(v1p)
    df["log_devices_v1"] = np.log1p(v1d)
    df["vecinos_con_data"] = v1n
    df["log_pings_v2"] = np.log1p(v2p)
    df["log_devices_v2"] = np.log1p(v2d)
    return df


def knn_features(train_coords, train_y, query_coords, ks=(3, 5, 10), excluir_propio=False):
    """Media ponderada del target de los k vecinos mas cercanos, para varios k."""
    out = {}
    max_k = max(ks) + (1 if excluir_propio else 0)
    nn = NearestNeighbors(n_neighbors=min(max_k, len(train_coords))).fit(train_coords)
    dist, idx = nn.kneighbors(query_coords)
    if excluir_propio:
        dist, idx = dist[:, 1:], idx[:, 1:]
    for k in ks:
        d, ix = dist[:, :k], idx[:, :k]
        w = 1.0 / (d + 1e-6)
        out[f"knn{k}_pond"] = (train_y[ix] * w).sum(axis=1) / w.sum(axis=1)
    out["knn_dist"] = dist[:, :5].mean(axis=1)
    return out


print("Construyendo features...")
train_f = construir_features(train)
test_f = construir_features(test)

BASE_FEATURES = ["log_pings", "log_devices", "pings_por_device",
                 "log_pings_v1", "log_devices_v1",
                 "log_pings_v2", "log_devices_v2",
                 "lat", "lon",
                 "p_noche", "p_finde", "p_madrugada", "p_laboral",
                 "entropia_horaria"]
KNN_FEATURES = ["knn3_pond", "knn5_pond", "knn10_pond", "knn_dist"]
FEATURES = BASE_FEATURES + KNN_FEATURES

y = train_f["cost_of_living"].values
coords_train = train_f[["lat", "lon"]].values
coords_test = test_f[["lat", "lon"]].values

# ---------- Modelo ----------
params = dict(
    objective="regression", metric="rmse",
    n_estimators=800, learning_rate=0.02,
    num_leaves=7, min_child_samples=15,
    subsample=0.8, colsample_bytree=0.7,
    reg_alpha=0.1, reg_lambda=0.1,
    random_state=42, verbosity=-1,
)

# ---------- Validacion cruzada ----------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
rmses = []
pred_test = np.zeros(len(test_f))

for i, (tr, va) in enumerate(kf.split(train_f)):
    Xtr = train_f.iloc[tr].copy()
    Xva = train_f.iloc[va].copy()
    ytr = y[tr]

    # KNN sin fuga: solo targets del fold de entrenamiento; el propio punto excluido
    for k_, v in knn_features(coords_train[tr], ytr, coords_train[tr], excluir_propio=True).items():
        Xtr[k_] = v
    for k_, v in knn_features(coords_train[tr], ytr, coords_train[va]).items():
        Xva[k_] = v

    m = lgb.LGBMRegressor(**params)
    m.fit(Xtr[FEATURES], ytr,
          eval_set=[(Xva[FEATURES], y[va])],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    pv = m.predict(Xva[FEATURES])
    rmse = mean_squared_error(y[va], pv) ** 0.5
    rmses.append(rmse)
    print(f"Fold {i+1}: RMSE = {rmse:.4f}")

    Xte = test_f.copy()
    for k_, v in knn_features(coords_train[tr], ytr, coords_test).items():
        Xte[k_] = v
    pred_test += m.predict(Xte[FEATURES]) / kf.n_splits

print(f"\nRMSE promedio CV: {np.mean(rmses):.4f} (+/- {np.std(rmses):.4f})")

# ---------- Importancia ----------
imp = pd.Series(m.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nImportancia de features:\n", imp)

# ---------- Submission ----------
sub = pd.DataFrame({
    "hex_id": test_f["hex_id"],
    "cost_of_living": np.clip(pred_test, 0, 1),
})
sub.to_csv("submission.csv", index=False)
print(f"\nGuardado submission.csv con {len(sub)} filas")
print(sub.head())