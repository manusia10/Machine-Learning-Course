#step 4

import os
import joblib
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

from load_data import BASE_DIR, CSV_DIR
from preprocess import load_train_test

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
MODEL_DIR = os.path.join(BASE_DIR, "model")
BASE_MODEL_FILE = os.path.join(MODEL_DIR, "knn_base.pkl")


def make_knn(params=None, scale=True):
    ## KNN uses distance, so every feature must have the same scale
    ## params = dict of KNN parameters (None = use default : k = 5)
    if params is None:
        params = {}
    steps = []
    if scale:
        steps.append(("scaler", StandardScaler()))   ## mean = 0, std = 1
    steps.append(("knn", KNeighborsClassifier(**params)))
    return Pipeline(steps)


def evaluate(model, X, y):
    ## return accuracy and macro f1-score
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average="macro")
    return acc, f1


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = load_train_test()

    ## train 2 baseline models to see the effect of scaling
    rows = []
    for name, scale in [("no_scaling", False), ("baseline", True)]:
        model = make_knn(scale=scale)
        model.fit(X_train, y_train)

        train_acc, train_f1 = evaluate(model, X_train, y_train)
        test_acc, test_f1 = evaluate(model, X_test, y_test)

        print("--- KNN k=5 :", name, "---")
        print("Train accuracy  : %.4f" % train_acc)
        print("Test accuracy   : %.4f" % test_acc)
        print("Test F1 (macro) : %.4f\n" % test_f1)

        rows.append({"model": name,
                     "train_accuracy": round(train_acc, 4),
                     "train_f1": round(train_f1, 4),
                     "test_accuracy": round(test_acc, 4),
                     "test_f1": round(test_f1, 4)})

        if scale:
            joblib.dump(model, BASE_MODEL_FILE)

    ## save the result
    pd.DataFrame(rows).to_csv(os.path.join(CSV_DIR, "04_baseline_result.csv"), index=False)
    print("Saved model to model/knn_base.pkl")


if __name__ == "__main__":
    main()
