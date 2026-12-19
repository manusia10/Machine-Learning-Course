# tune_kmean.py
# ขั้นที่ 5: ลองเปลี่ยนค่า parameter ของ K-Means แล้วดูว่าผลต่างกันไหม
#   scaler     : standard, minmax, robust
#   n_clusters : 2, 3, 4, 5, 6
#   n_init     : 1, 10, 20
# Input : results/ecg_features.csv
# Output: results/tuning_result.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from evaluation import purity_score

OUT_DIR = "results"

SCALERS = {
    "standard": StandardScaler(),
    "minmax": MinMaxScaler(),
    "robust": RobustScaler(),
}


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    label = df["label"]

    rows = []
    for scaler_name in SCALERS:
        X = SCALERS[scaler_name].fit_transform(df.drop(columns="label"))
        for k in [2, 3, 4, 5, 6]:
            for n_init in [1, 10, 20]:
                model = KMeans(n_clusters=k, n_init=n_init, random_state=42)
                cluster = model.fit_predict(X)
                rows.append({
                    "scaler": scaler_name,
                    "k": k,
                    "n_init": n_init,
                    "silhouette": silhouette_score(X, cluster),
                    "ARI": adjusted_rand_score(label, cluster),
                    "purity": purity_score(label, cluster),
                })

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)
    print(tuning.to_string(index=False))
    print("Saved -> results/tuning_result.csv")
