import glob
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import r2_score

csv_files = glob.glob("data/*.csv")
csv_file = csv_files[0]
print(f"Loading dataset: {csv_file}")
df = pd.read_csv(csv_file)

feats = ["lat", "lon", "elevation", "ndvi", "evi", "month", "doy"]
X_all = df[feats].fillna(0)
y_all = df["lst_celsius"]

# 1. KMeans Spatial Micro-Climate Clustering
city_grp = df.groupby(["city", "district"], as_index=False).agg(
    lat=("lat", "mean"), lon=("lon", "mean"),
    elevation=("elevation", "mean"), ndvi=("ndvi", "mean"),
    lst_celsius=("lst_celsius", "mean")
)
sc_c = StandardScaler()
km = KMeans(n_clusters=4, random_state=42, n_init=10)
city_grp["Cluster_ID"] = km.fit_predict(sc_c.fit_transform(city_grp[["elevation", "ndvi", "lst_celsius"]]))
cluster_order = city_grp.groupby("Cluster_ID")["lst_celsius"].mean().sort_values().index.tolist()
names = ["1. Alpine Cool Zone", "2. Mid-Hill Moderate", "3. Valley Heat Trap", "4. Terai Industrial Oven"]
city_grp["Micro-Climate Cluster"] = city_grp["Cluster_ID"].map({cid: names[i] for i, cid in enumerate(cluster_order)})

# 2. Isolation Forest Heatwave Anomaly Detector
iso = IsolationForest(contamination=0.015, random_state=42)
anom_flags = iso.fit_predict(df[["elevation", "ndvi", "lst_celsius"]])
anomalies = df[anom_flags == -1].sort_values("lst_celsius", ascending=False).head(10)

# 3. Deep Learning Neural Network (MLPRegressor)
sc_x = StandardScaler()
X_scaled = sc_x.fit_transform(X_all)
mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=80, random_state=42)
mlp.fit(X_scaled, y_all)
mlp_r2 = round(float(r2_score(y_all, mlp.predict(X_scaled))), 4)

# 4. Quantile Regression (P90 Worst-Case Heatwave Bound)
q90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=120, max_depth=4, random_state=42)
q90.fit(X_all, y_all)

# 5. Bayesian Ridge Uncertainty Estimator
bayes = BayesianRidge()
bayes.fit(X_scaled, y_all)

joblib.dump({
    "city_clusters": city_grp,
    "top_anomalies": anomalies,
    "mlp_score": mlp_r2,
    "q90_model": q90,
    "bayes_model": bayes,
    "sc_x": sc_x
}, "models/advanced_geo_models.pkl")

print("✅ DONE! 'models/advanced_geo_models.pkl' saved successfully!")
