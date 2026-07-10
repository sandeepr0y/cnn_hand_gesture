"""
merge_datasets.py

Merge the original gesture dataset and the mode gesture dataset
into one master dataset.

Author:
    Risav Prasad

Project:
    AI Human Computer Interaction System
"""

import os
import pandas as pd

# ==========================================================
# PROJECT PATHS
# ==========================================================

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

DATASET_FOLDER = os.path.join(PROJECT_ROOT, "datasets")

HAND_DATASET = os.path.join(
    DATASET_FOLDER,
    "hand_gestures_dataset.csv"
)

MODE_DATASET = os.path.join(
    DATASET_FOLDER,
    "mode_gestures_dataset.csv"
)

OUTPUT_DATASET = os.path.join(
    DATASET_FOLDER,
    "merged_dataset.csv"
)

# ==========================================================
# VERIFY FILES
# ==========================================================

if not os.path.exists(HAND_DATASET):
    raise FileNotFoundError(f"Hand dataset not found:\n{HAND_DATASET}")

if not os.path.exists(MODE_DATASET):
    raise FileNotFoundError(f"Mode dataset not found:\n{MODE_DATASET}")

# ==========================================================
# LOAD DATASETS
# ==========================================================

EXPECTED_COLUMNS = 64


def load_gesture_csv(path, expected_cols=EXPECTED_COLUMNS):
    """Load a gesture CSV whether or not it has a header row,
    returning a headerless, position-indexed dataframe."""

    df = pd.read_csv(path, header=None)

    first_row_numeric = pd.to_numeric(df.iloc[0], errors="coerce")
    if first_row_numeric.isna().any():
        # First row was a text header row -> drop it
        df = df.iloc[1:].reset_index(drop=True)

    df.columns = range(df.shape[1])
    df = df.apply(pd.to_numeric)

    if df.shape[1] != expected_cols:
        raise ValueError(
            f"{path} has {df.shape[1]} columns. Expected {expected_cols}."
        )

    return df


print("=" * 60)
print("Loading datasets...")
print("=" * 60)

hand_df = load_gesture_csv(HAND_DATASET)

mode_df = load_gesture_csv(MODE_DATASET)

print(f"\nHand Dataset Shape : {hand_df.shape}")
print(f"Mode Dataset Shape : {mode_df.shape}")

# ==========================================================
# MERGE
# ==========================================================

merged_df = pd.concat(
    [hand_df, mode_df],
    axis=0,
    ignore_index=True
)

print(f"\nMerged Shape : {merged_df.shape}")

# ==========================================================
# SHUFFLE
# ==========================================================

merged_df = merged_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ==========================================================
# SAVE
# ==========================================================

merged_df.to_csv(
    OUTPUT_DATASET,
    index=False,
    header=False
)

# ==========================================================
# REPORT
# ==========================================================

print("\nMerged Class Distribution\n")

distribution = (
    merged_df.iloc[:, -1]
    .value_counts()
    .sort_index()
)

for cls, count in distribution.items():
    print(f"Class {int(cls):2d} : {count}")

print("\nHand Dataset Classes")
print(sorted(hand_df.iloc[:, -1].unique()))

print("\nMode Dataset Classes")
print(sorted(mode_df.iloc[:, -1].unique()))

print("\nMerged dataset saved to:")
print(OUTPUT_DATASET)

print("\nDONE")