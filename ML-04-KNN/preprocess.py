#step 3

import os
import pandas as pd

from load_data import load_data, CSV_DIR

## ----- settings -----
CLASS_NAMES = ["Light", "Medium", "Maximum"]
LABEL_MAP = {"Light_Load": 0, "Medium_Load": 1, "Maximum_Load": 2}

## input features for the model (all must be numbers for KNN)
FEATURES = ["Usage_kWh",
            "Lagging_Current_Reactive.Power_kVarh",
            "Leading_Current_Reactive_Power_kVarh",
            "CO2(tCO2)",
            "Lagging_Current_Power_Factor",
            "Leading_Current_Power_Factor",
            "NSM",                ## seconds from midnight (time of day)
            "IsWeekend",
            "DayOfWeek",
            "IsWinter"]           ## Nov-Feb use a different load schedule
TARGET = "Load_Level"

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")


def clean_data(df):
    ## drop rows that have missing values
    before = len(df)
    df = df.dropna()
    print("Drop missing rows :", before - len(df))
    return df


def make_features(df):
    ## change text columns into numbers
    df = df.copy()
    df["IsWeekend"] = (df["WeekStatus"] == "Weekend").astype(int)
    df["DayOfWeek"] = df.index.dayofweek      ## 0 = Monday, 6 = Sunday
    df["IsWinter"] = df.index.month.isin([11, 12, 1, 2]).astype(int)
    return df


def make_label(df):
    ## the dataset already has a label -> change text into 0, 1, 2
    df = df.copy()
    df[TARGET] = df["Load_Type"].map(LABEL_MAP)
    if df[TARGET].isna().any():
        raise ValueError("Unknown Load_Type found in data")
    df[TARGET] = df[TARGET].astype(int)
    return df


def preprocess(df):
    df = clean_data(df)
    df = make_features(df)
    df = make_label(df)

    X = df[FEATURES]
    y = df[TARGET]

    ## first 80 % of time = train, last 20 % = test
    ## NOTE : scaling is NOT done here. It is inside the model (Pipeline)
    ##        so that the scaler learns from the train data only
    n = int(len(df) * 0.8)
    X_train, X_test = X[:n], X[n:]
    y_train, y_test = y[:n], y[n:]

    return df, X_train, X_test, y_train, y_test


def load_train_test():
    ## used by other files : read the saved train / test csv
    ## if not found, run preprocess first
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        print("Train/Test file not found -> run preprocess first")
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0)
    test = pd.read_csv(TEST_FILE, index_col=0)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    return X_train, X_test, y_train, y_test


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()
    df, X_train, X_test, y_train, y_test = preprocess(df)

    ## save the result
    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE)

    ## class count in each set
    count = pd.DataFrame({"train": y_train.value_counts(),
                          "test": y_test.value_counts()})
    count = count.reindex([0, 1, 2], fill_value=0)
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nTrain size :", X_train.shape)
    print("Test size  :", X_test.shape)
    print("\n--- Class count ---")
    print(count)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()
