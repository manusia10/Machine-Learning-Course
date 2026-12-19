# k_cluster_run.py
# รันทุกขั้นตอนตามลำดับ

import subprocess
import sys

steps = ["load_data.py", "preprocess.py", "k_mean.py", "evaluation.py", "tune_kmean.py", "plot_result.py"]

for step in steps:
    print("\n==========", step, "==========", flush=True)
    subprocess.run([sys.executable, step], check=True)

print("\nDone! See results/ and figures/")
