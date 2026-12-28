#step 1

import os
import pandas as pd

## ----- folder settings -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")

## ----- data settings -----
DATA_FILE = os.path.join(BASE_DIR, "dataset", "Steel_industry_data.csv")
TIME_COL = "date"               ## date-time column (day/month/year)


def load_data():
    ## read the csv -> return : Datetime (index) + all other columns
    print("Loading data from :", DATA_FILE)
    df = pd.read_csv(DATA_FILE)
    df.columns = df.columns.str.strip()

    ## keep the row order of the file (it is already in time order)
    ## NOTE : do not sort by time, the 00:00 row is the END of that day
    time = pd.to_datetime(df.pop(TIME_COL), format="%d/%m/%Y %H:%M")
    df.index = pd.DatetimeIndex(time, name="Datetime")

    print("Data shape :", df.shape)
    return df


def data_summary(df):
    ## make a simple summary table for each column
    summary = pd.DataFrame()
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["unique"] = df.nunique()
    num = df.select_dtypes("number")          ## text columns have no mean
    summary["mean"] = num.mean().round(4)
    summary["std"] = num.std().round(4)
    summary["min"] = num.min()
    summary["max"] = num.max()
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
