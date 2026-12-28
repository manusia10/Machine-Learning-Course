#step 2

import os
import matplotlib
matplotlib.use("Agg")   ## save image only, do not open a window
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR
from preprocess import (clean_data, make_features, make_label,
                        CLASS_NAMES, FEATURES, TARGET)

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def plot_histogram(df):
    ## distribution of each feature
    ## (the ranges are very different -> KNN needs scaling)
    df[FEATURES].hist(bins=40, figsize=(13, 9), color="steelblue", edgecolor="black")
    plt.suptitle("Histogram of features")
    save_fig("02_histogram.png")


def plot_correlation(df):
    ## correlation between features
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap")
    save_fig("02_correlation.png")


def plot_hour_profile(df):
    ## average usage for each hour of day (weekday vs weekend)
    profile = df.groupby([df.index.hour, "WeekStatus"])["Usage_kWh"].mean().unstack()
    profile.plot(figsize=(9, 4), marker="o")
    plt.title("Average usage by hour of day")
    plt.xlabel("Hour")
    plt.ylabel("kWh per 15 min")
    plt.grid(alpha=0.3)
    save_fig("02_hour_profile.png")


def plot_class_distribution(df):
    ## how many samples in each class (Light / Medium / Maximum)
    count = df[TARGET].value_counts().reindex([0, 1, 2], fill_value=0)
    plt.figure(figsize=(6, 4))
    plt.bar(CLASS_NAMES, count.values, color=["green", "gold", "red"])
    plt.title("Class distribution")
    plt.ylabel("Count")
    save_fig("02_class_distribution.png")


def plot_boxplot_by_class(df):
    ## look at each feature for each class
    fig, axes = plt.subplots(3, 4, figsize=(17, 11))
    for ax, col in zip(axes.flatten(), FEATURES):
        sns.boxplot(x=TARGET, y=col, data=df, ax=ax)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("")
    for ax in axes.flatten()[len(FEATURES):]:   ## hide the empty boxes
        ax.axis("off")
    plt.suptitle("Features by class")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = load_data()
    df = clean_data(df)
    df = make_features(df)
    df = make_label(df)

    plot_histogram(df)
    plot_correlation(df)
    plot_hour_profile(df)
    plot_class_distribution(df)
    plot_boxplot_by_class(df)


if __name__ == "__main__":
    main()
