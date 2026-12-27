#step 1

import os
import pandas as pd

## ----- folder settings -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")

## ----- data settings (new dataset -> change only this part) -----
DATA_FILE = os.path.join(BASE_DIR, "archive", "archive", "halfhourly_dataset",
                         "halfhourly_dataset", "block_0.csv")
SEP = ","                       ## column separator
NA_VALUE = "Null"               ## how missing values are written
TIME_COL = "tstp"               ## date-time column
POWER_COL = "energy(kWh/hh)"    ## power or energy column
TO_KW = 2                       ## kWh per half hour x 2 = kW (already kW -> 1)
ID_COL = "LCLid"                ## house column (only one house -> None)
HOUSE_ID = "MAC000246"          ## the house with the longest record in block_0


def load_data():
    ## read any dataset -> always return : Datetime (index) + Power (kW)
    print("Loading data from :", DATA_FILE)
    df = pd.read_csv(DATA_FILE, sep=SEP, na_values=NA_VALUE)
    df.columns = df.columns.str.strip()

    if ID_COL is not None:
        df = df[df[ID_COL] == HOUSE_ID]

    time = pd.to_datetime(df[TIME_COL], format="mixed")
    df = pd.DataFrame({"Power": df[POWER_COL].values * TO_KW},
                      index=pd.DatetimeIndex(time, name="Datetime")).sort_index()

    print("Data shape :", df.shape)
    return df


def data_summary(df):
    ## make a simple summary table for each column
    summary = pd.DataFrame()
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["missing_%"] = (df.isna().mean() * 100).round(3)
    summary["mean"] = df.mean().round(4)
    summary["std"] = df.std().round(4)
    summary["min"] = df.min()
    summary["max"] = df.max()
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Time range ---")
    print("Start :", df.index.min())
    print("End   :", df.index.max())

    summary = data_summary(df)
    print("\n--- Data summary ---")
    print(summary)

    ## save the result
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"))
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()