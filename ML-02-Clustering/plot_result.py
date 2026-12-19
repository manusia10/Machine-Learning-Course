# plot_result.py
# ขั้นที่ 6: อ่านไฟล์ผลลัพธ์แล้ววาดกราฟ
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"
FS = 125
LABELS = ["N", "S", "V", "F", "Q"]


def save(file_name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, file_name), dpi=150)
    plt.close()


def plot_raw_signal():
    # ตัวอย่างสัญญาณชนิดละ 1 beat
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    time = [i / FS for i in range(187)]

    fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    for i, name in enumerate(LABELS):
        row = raw[raw["label"] == name].iloc[0]
        axes[i].plot(time, row.drop("label"))
        axes[i].set_title("Class " + name)
    axes[-1].set_xlabel("Time (s)")
    save("1_raw_signal.png")


def plot_feature_boxplot():
    feat = pd.read_csv(os.path.join(OUT_DIR, "ecg_features.csv"))
    show = ["length", "mean", "std", "kurtosis", "line_length", "rel_low"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [feat[feat["label"] == name][col] for name in LABELS]
        axes[i].boxplot(data, tick_labels=LABELS)
        axes[i].set_title(col)
    save("2_feature_boxplot.png")


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(elbow["k"], elbow["inertia"], "o-")
    axes[0].set_title("Elbow method (inertia)")
    axes[0].set_xlabel("k")
    axes[1].plot(elbow["k"], elbow["silhouette"], "o-")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k")
    save("3_elbow.png")


def plot_cluster_pca(cluster_col, file_name):
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # ซ้าย: ชนิดจริง
    for name in LABELS:
        sub = res[res["label"] == name]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=10, label=name)
    axes[0].set_title("True label")
    axes[0].legend()

    # ขวา: กลุ่มที่ K-Means จัดให้
    for c in sorted(res[cluster_col].unique()):
        sub = res[res[cluster_col] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=10, label="Cluster " + str(c))
    axes[1].set_title("K-Means (" + cluster_col + ")")
    axes[1].legend()
    save(file_name)


def plot_crosstab(csv_name, title, file_name):
    ct = pd.read_csv(os.path.join(OUT_DIR, csv_name), index_col=0)

    plt.figure(figsize=(7, 5))
    plt.imshow(ct.values, cmap="Blues")
    plt.xticks(range(len(ct.columns)), ["Cluster " + c for c in ct.columns])
    plt.yticks(range(len(ct.index)), ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            plt.text(j, i, v, ha="center", va="center", color=color)
    plt.title(title)
    plt.colorbar()
    save(file_name)


def plot_tuning():
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[t["n_init"] == 10]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for i, metric in enumerate(["silhouette", "ARI"]):
        for scaler in ["standard", "minmax", "robust"]:
            sub = t[t["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[metric], "o-", label=scaler)
        axes[i].set_title(metric)
        axes[i].set_xlabel("k")
        axes[i].legend()
    save("8_tuning.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca("cluster_k5", "4_cluster_pca_k5.png")
    plot_cluster_pca("cluster_k2", "5_cluster_pca_k2.png")
    plot_crosstab("crosstab_k5.csv", "True label vs Cluster (k=5)", "6_crosstab_k5.png")
    plot_crosstab("crosstab_k2.csv", "Normal/Abnormal vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_tuning()
    print("Saved all figures in folder:", FIG_DIR)
