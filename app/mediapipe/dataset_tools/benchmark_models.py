"""
benchmark_models.py

Compares the two trained gesture models (SVM vs Random Forest) on
accuracy, inference latency/FPS, and memory footprint, using the exact
same held-out validation split dataset_tools/train_andcompare.py used
(same per-class fraction and random_state), so no retraining happens here
-- this benchmarks what's actually saved on disk right now.

Run after training: `python dataset_tools/train_andcompare.py` first,
then this script.
"""

import os
import sys
import time
import tracemalloc

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.mediapipe.config.paths import MERGED_DATASET, SVM_MODEL, RF_MODEL, LOG_FOLDER

TRAIN_FRACTION = 0.9  # must match dataset_tools/train_andcompare.py
LATENCY_SAMPLES = 200
RESULTS_FILE = os.path.join(LOG_FOLDER, "benchmark_results.txt")

MODELS = {
    "SVM": SVM_MODEL,
    "Random Forest": RF_MODEL,
}


def build_validation_split():
    """Reproduce the exact 90/10 per-class validation split used at
    training time, so accuracy numbers here match a genuine held-out set
    (not data the models were trained on)."""
    if not os.path.exists(MERGED_DATASET):
        raise FileNotFoundError(f"Could not find '{MERGED_DATASET}'. Run merge_datasets.py first.")

    df = pd.read_csv(MERGED_DATASET, header=None)
    feature_headers = [f"feat_{i}" for i in range(63)]
    df.columns = feature_headers + ["Gesture_ID"]

    X_val_list, y_val_list = [], []
    for gesture in df["Gesture_ID"].unique():
        gesture_df = df[df["Gesture_ID"] == gesture].sample(frac=1, random_state=42).reset_index(drop=True)
        split_idx = int(len(gesture_df) * TRAIN_FRACTION)
        val_slice = gesture_df.iloc[split_idx:]
        X_val_list.append(val_slice.iloc[:, :-1].values)
        y_val_list.append(val_slice.iloc[:, -1].values)

    return np.vstack(X_val_list), np.concatenate(y_val_list)


def benchmark_model(name, path, X_val, y_val):
    if not os.path.exists(path):
        print(f"  {name}: skipped ('{path}' not found)")
        return None

    tracemalloc.start()
    model = joblib.load(path)
    _, load_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    preds = model.predict(X_val)
    accuracy = accuracy_score(y_val, preds)

    n = min(LATENCY_SAMPLES, len(X_val))
    sample_idx = np.random.RandomState(42).choice(len(X_val), size=n, replace=False)
    latencies = []
    for i in sample_idx:
        t0 = time.perf_counter()
        model.predict([X_val[i]])
        latencies.append(time.perf_counter() - t0)

    avg_latency_ms = float(np.mean(latencies) * 1000)
    fps = 1000.0 / avg_latency_ms if avg_latency_ms > 0 else float("inf")
    disk_size_kb = os.path.getsize(path) / 1024

    return {
        "name": name,
        "accuracy": accuracy,
        "avg_latency_ms": avg_latency_ms,
        "fps": fps,
        "load_peak_mb": load_peak_bytes / (1024 * 1024),
        "disk_size_kb": disk_size_kb,
    }


def format_report(results):
    lines = []
    lines.append("=" * 70)
    lines.append(" GESTURE MODEL BENCHMARK")
    lines.append("=" * 70)
    lines.append(
        f"{'Model':<15}{'Accuracy':>10}{'Latency(ms)':>14}{'FPS':>10}"
        f"{'LoadMem(MB)':>14}{'DiskSize(KB)':>14}"
    )
    lines.append("-" * 70)
    for r in results:
        if r is None:
            continue
        lines.append(
            f"{r['name']:<15}{r['accuracy'] * 100:>9.2f}%{r['avg_latency_ms']:>13.3f}"
            f"{r['fps']:>10.1f}{r['load_peak_mb']:>14.3f}{r['disk_size_kb']:>14.1f}"
        )
    lines.append("=" * 70)
    return "\n".join(lines)


def main():
    print("Loading validation split from merged dataset...")
    X_val, y_val = build_validation_split()
    print(f"Validation samples: {len(X_val)}\n")

    results = [benchmark_model(name, path, X_val, y_val) for name, path in MODELS.items()]

    report = format_report(results)
    print(report)

    os.makedirs(LOG_FOLDER, exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        f.write(report + "\n")
    print(f"\nSaved report to '{RESULTS_FILE}'")


if __name__ == "__main__":
    main()
