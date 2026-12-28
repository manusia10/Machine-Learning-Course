#step 5

import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate

from load_data import CSV_DIR
from preprocess import load_train_test
from knn_model import PLOT_DIR, MODEL_DIR, make_knn

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "knn_best.pkl")

## ----- parameters to search -----
K_LIST = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51]
PARAM_GRID = {
    "knn__n_neighbors": K_LIST,                  ## number of neighbors (k)
    "knn__weights": ["uniform", "distance"],     ## vote equally / near = more
    "knn__p": [1, 2],                            ## 1 = Manhattan, 2 = Euclidean
}
CV = TimeSeriesSplit(n_splits=5)


def grid_search(X_train, y_train):
    ## try every combination in PARAM_GRID (10*2*2 = 40 models x 5 folds)
    grid = GridSearchCV(make_knn(), PARAM_GRID, cv=CV, scoring="accuracy",
                        n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    return grid


def k_curve(X_train, y_train, best_params):
    ## change only k, keep other best parameters
    ## to see underfitting / overfitting
    rows = []
    for k in K_LIST:
        model = make_knn()
        model.set_params(**best_params)
        model.set_params(knn__n_neighbors=k)
        cv = cross_validate(model, X_train, y_train, cv=CV,
                            scoring="accuracy", return_train_score=True)
        rows.append({"k": k,
                     "train_accuracy": cv["train_score"].mean(),
                     "val_accuracy": cv["test_score"].mean()})
    return pd.DataFrame(rows)


def plot_k_curve(curve):
    plt.figure(figsize=(9, 5))
    plt.plot(curve["k"], curve["train_accuracy"], marker="o", label="Train")
    plt.plot(curve["k"], curve["val_accuracy"], marker="o", label="Validation (5-fold)")
    plt.title("Accuracy vs k")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_k_curve.png"), dpi=120)
    plt.close()


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()

    print("Start grid search ...")
    grid = grid_search(X_train, y_train)

    print("\n--- Best parameters ---")
    print(grid.best_params_)
    print("Best CV accuracy : %.4f" % grid.best_score_)

    ## save all grid search result
    cv_result = pd.DataFrame(grid.cv_results_)
    keep = ["param_knn__n_neighbors", "param_knn__weights", "param_knn__p",
            "mean_test_score", "std_test_score", "rank_test_score"]
    cv_result[keep].sort_values("rank_test_score").to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False)

    best = dict(grid.best_params_)
    best["best_cv_accuracy"] = round(grid.best_score_, 4)
    pd.DataFrame([best]).to_csv(os.path.join(CSV_DIR, "05_best_params.csv"), index=False)

    ## k curve
    print("\nMake k curve ...")
    curve = k_curve(X_train, y_train, grid.best_params_)
    curve.round(4).to_csv(os.path.join(CSV_DIR, "05_k_curve.csv"), index=False)
    plot_k_curve(curve)

    ## the best model (already trained again on all training data)
    joblib.dump(grid.best_estimator_, BEST_MODEL_FILE)
    print("\nSaved model to model/knn_best.pkl")


if __name__ == "__main__":
    main()
