import os
import sys

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from app.mediapipe.config.paths import MERGED_DATASET, SVM_MODEL, RF_MODEL, MODEL_FOLDER

# 1. Load Dataset without headers (merge_datasets.py writes merged_dataset.csv
# without a header row, and it is the full 15-class dataset -- ids 0-9
# interaction gestures + 10-14 mode-activation gestures).
if not os.path.exists(MERGED_DATASET):
    raise FileNotFoundError(
        f"Could not find '{MERGED_DATASET}'. Run merge_datasets.py first."
    )

df = pd.read_csv(MERGED_DATASET, header=None)

# Manually name all 64 columns
feature_headers = [f"feat_{i}" for i in range(63)]
df.columns = feature_headers + ["Gesture_ID"]

print("=" * 60)
print(" DATASET LOADED SUCCESSFULLY")
print("=" * 60)
print(f"Total data rows found: {len(df)}")
print(f"Unique gestures detected: {sorted(df['Gesture_ID'].unique())}\n")

# 2. Custom Per-Gesture Split (90% train / 10% validation, fraction-based so
# it tolerates classes with slightly fewer/more than 500 collected samples).
TRAIN_FRACTION = 0.9

X_train_list, X_val_list = [], []
y_train_list, y_val_list = [], []

unique_gestures = df['Gesture_ID'].unique()

for gesture in unique_gestures:
    gesture_df = df[df['Gesture_ID'] == gesture]

    # Shuffle the samples inside this specific gesture class randomly
    gesture_df = gesture_df.sample(frac=1, random_state=42).reset_index(drop=True)

    split_idx = int(len(gesture_df) * TRAIN_FRACTION)
    train_slice = gesture_df.iloc[:split_idx]
    val_slice = gesture_df.iloc[split_idx:]

    # Separate features and labels
    X_train_list.append(train_slice.iloc[:, :-1].values)
    y_train_list.append(train_slice.iloc[:, -1].values)

    X_val_list.append(val_slice.iloc[:, :-1].values)
    y_val_list.append(val_slice.iloc[:, -1].values)

# Combine chunks back into final arrays
X_train = np.vstack(X_train_list)
y_train = np.concatenate(y_train_list)
X_val = np.vstack(X_val_list)
y_val = np.concatenate(y_val_list)

print(f"Dataset successfully split!")
print(f"Training set shape: {X_train.shape} | Validation set shape: {X_val.shape}\n")

print("=" * 60)
print(" 1. TRAINING RANDOM FOREST CLASSIFIER")
print("=" * 60)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_val)
rf_acc = accuracy_score(y_val, rf_preds)
print(f"Random Forest Validation Accuracy: {rf_acc * 100:.2f}%")
print("\nRandom Forest Detailed Report:")
print(classification_report(y_val, rf_preds))

print("=" * 60)
print(" 2. TRAINING SUPPORT VECTOR MACHINE (SVM)")
print("=" * 60)
svm_model = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
svm_model.fit(X_train, y_train)
svm_preds = svm_model.predict(X_val)
svm_acc = accuracy_score(y_val, svm_preds)
print(f"SVM Validation Accuracy: {svm_acc * 100:.2f}%")
print("\nSVM Detailed Report:")
print(classification_report(y_val, svm_preds))

# 3. Export and Save BOTH Models explicitly, to the paths core/classifier.py
# actually loads from (config.paths.SVM_MODEL / RF_MODEL), so retraining
# takes effect immediately without any manual file copying.
print("=" * 60)
print(" SAVING MODELS TO DISK")
print("=" * 60)

joblib.dump(rf_model, RF_MODEL)
joblib.dump(svm_model, SVM_MODEL)
print(f"Saved: '{RF_MODEL}'")
print(f"Saved: '{SVM_MODEL}'")

# Still save a generic 'best' model copy for convenience (human comparison
# only -- nothing in the runtime app reads this path).
best_model_path = os.path.join(MODEL_FOLDER, "best_gesture_model.pkl")
if rf_acc >= svm_acc:
    print(f"\nRandom Forest won the accuracy comparison! Copy saved as '{best_model_path}'")
    joblib.dump(rf_model, best_model_path)
else:
    print(f"\nSVM won the accuracy comparison! Copy saved as '{best_model_path}'")
    joblib.dump(svm_model, best_model_path)
