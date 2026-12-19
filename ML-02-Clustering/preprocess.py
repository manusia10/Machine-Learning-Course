# preprocess.py
# ขั้นที่ 2: เตรียมข้อมูล
#   2.1 ตัดเลข 0 ที่เติมไว้ท้ายสัญญาณออก
#   2.2 กรองสัญญาณรบกวนความถี่สูงด้วย low-pass filter 40 Hz
#   2.3 คำนวณ feature ของแต่ละ beat
# Input : results/ecg_raw.csv
# Output: results/ecg_features.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from scipy.stats import skew, kurtosis

OUT_DIR = "results"
FS = 125        # จำนวนจุดต่อวินาที (Hz)
CUTOFF = 40     # ความถี่สูงสุดที่เก็บไว้ (Hz)

# ช่วงความถี่ที่ใช้ดูพลังงานของสัญญาณ (Hz)
BANDS = {
    "low": [0.5, 5],
    "mid": [5, 15],
    "high": [15, 40],
}


def remove_padding(signal):
    # หาจุดสุดท้ายที่ไม่ใช่ 0 แล้วตัดส่วนหลังจากนั้นทิ้ง
    last = np.nonzero(signal)[0][-1]
    return signal[:last + 1]


def lowpass_filter(signal):
    b, a = butter(4, CUTOFF / (FS / 2), btype="low")
    return filtfilt(b, a, signal)


def extract_features(signal):
    f = {}
    # ดูจากรูปร่างของสัญญาณ
    f["length"] = len(signal) / FS
    f["mean"] = np.mean(signal)
    f["std"] = np.std(signal)
    f["min"] = np.min(signal)
    f["max"] = np.max(signal)
    f["skewness"] = skew(signal)
    f["kurtosis"] = kurtosis(signal)
    f["line_length"] = np.sum(np.abs(np.diff(signal)))

    # ดูจากความถี่: แต่ละช่วงมีพลังงานคิดเป็นสัดส่วนเท่าไร
    freqs, psd = welch(signal, fs=FS, nperseg=len(signal), nfft=256)
    total = np.sum(psd)
    for name in BANDS:
        low, high = BANDS[name]
        idx = (freqs >= low) & (freqs < high)
        f["rel_" + name] = np.sum(psd[idx]) / total
    return f


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "ecg_raw.csv"))
    signals = raw.drop(columns="label").values
    print("Raw data:", raw.shape)

    rows = []
    for signal in signals:
        signal = remove_padding(signal)
        signal = lowpass_filter(signal)
        rows.append(extract_features(signal))

    features = pd.DataFrame(rows)
    features.insert(0, "label", raw["label"])

    features.to_csv(os.path.join(OUT_DIR, "ecg_features.csv"), index=False)
    print("Feature table:", features.shape)
    print("Missing values:", features.isnull().sum().sum())
    print("Saved -> results/ecg_features.csv")
