# load_data.py
# ขั้นที่ 1: โหลดข้อมูล ECG แล้วสุ่มมาคลาสละ 500 แถว
# 1 แถว = หัวใจเต้น 1 ครั้ง (187 จุด, 125 Hz) คอลัมน์สุดท้ายคือชนิดการเต้น
# Output: results/ecg_raw.csv

import os
import pandas as pd

DATA_FILE = "ECG-dataset/mitbih_train.csv"
OUT_DIR = "results"
N_PER_CLASS = 500

# เลขในไฟล์ -> ชื่อชนิดการเต้น
LABEL_NAME = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    # ไฟล์นี้ไม่มีชื่อคอลัมน์ เลยตั้งชื่อเอง x0, x1, ..., x186, label
    df = pd.read_csv(DATA_FILE, header=None)
    df.columns = ["x" + str(i) for i in range(187)] + ["label"]
    df["label"] = df["label"].map(LABEL_NAME)

    print("Data shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print(df["label"].value_counts())

    # คลาส N มีเยอะกว่าคลาสอื่นมาก เลยสุ่มมาให้เท่ากัน
    df = df.groupby("label").sample(n=N_PER_CLASS, random_state=42)
    print("After sampling:", df.shape)

    df.to_csv(os.path.join(OUT_DIR, "ecg_raw.csv"), index=False)
    print("Saved -> results/ecg_raw.csv")
