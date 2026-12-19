# evaluation.py
# ขั้นที่ 4: ประเมินผลการจัดกลุ่ม
#   ไม่ใช้ label : Silhouette (สูงดี), Davies-Bouldin (ต่ำดี)
#   เทียบกับ label: ARI, NMI, Purity (สูงดี)
# Input : results/ecg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv, results/crosstab_k5.csv, results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score, normalized_mutual_info_score)

OUT_DIR = "results"


def purity_score(true_label, cluster):
    # แต่ละกลุ่มนับเฉพาะชนิดที่มีมากที่สุด แล้วหารด้วยจำนวนทั้งหมด
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / len(true_label)


def evaluate(X, true_label, cluster, name):
    return {
        "model": name,
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    features = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    X = StandardScaler().fit_transform(features.drop(columns="label"))

    label_5 = result["label"]
    # รวมเหลือ 2 ชนิด: N = ปกติ, ที่เหลือ = ผิดปกติ
    label_2 = label_5.apply(lambda x: "normal" if x == "N" else "abnormal")

    scores = [
        evaluate(X, label_5, result["cluster_k5"], "KMeans k=5"),
        evaluate(X, label_2, result["cluster_k2"], "KMeans k=2"),
    ]
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)
    print("=== Evaluation ===")
    print(scores.to_string(index=False))

    # ตารางดูว่าแต่ละกลุ่มมีชนิดไหนอยู่บ้าง
    ct5 = pd.crosstab(label_5, result["cluster_k5"])
    ct2 = pd.crosstab(label_2, result["cluster_k2"])
    ct5.to_csv(os.path.join(OUT_DIR, "crosstab_k5.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))
    print("\n", ct5)
    print("\n", ct2)
    print("\nSaved -> results/evaluation.csv, crosstab_k5.csv, crosstab_k2.csv")
