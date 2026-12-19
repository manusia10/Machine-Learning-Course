# k_mean.py
# ขั้นที่ 3: จัดกลุ่มด้วย K-Means
#   3.1 ปรับสเกล feature (mean = 0, std = 1)
#   3.2 ลอง k = 2 ถึง 10 (Elbow + Silhouette)
#   3.3 จัดกลุ่มด้วย k = 5 (การเต้น 5 ชนิด) และ k = 2 (ปกติ / ผิดปกติ)
#   3.4 ใช้ PCA ย่อเหลือ 2 มิติ เพื่อวาดกราฟ
# Input : results/ecg_features.csv
# Output: results/elbow_result.csv, results/cluster_result.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))

    # label ไม่ใช้ตอนจัดกลุ่ม ใช้แค่ตอนตรวจผล
    X = StandardScaler().fit_transform(df.drop(columns="label"))

    print("--- Elbow method ---")
    rows = []
    for k in range(2, 11):
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        cluster = model.fit_predict(X)
        sil = silhouette_score(X, cluster)
        rows.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    elbow = pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # จัดกลุ่มจริง
    km5 = KMeans(n_clusters=5, n_init=10, random_state=42)
    km2 = KMeans(n_clusters=2, n_init=10, random_state=42)

    result = df[["label"]].copy()
    result["cluster_k5"] = km5.fit_predict(X)
    result["cluster_k2"] = km2.fit_predict(X)

    # PCA ใช้วาดกราฟอย่างเดียว
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv")
