"""
classifier.py

Loads a trained gesture model (SVM or Random Forest, selected via
config.ACTIVE_MODEL or an explicit override) and predicts gesture IDs.
The classifier is intentionally unaware of what any gesture means -- it
only returns a class ID and a confidence score. It never decides
application behavior.
"""

import joblib
import numpy as np

from app.mediapipe.config.config import ACTIVE_MODEL, SVM_MODEL, RF_MODEL, BEST_MODEL

MODEL_PATHS = {
    "svm": SVM_MODEL,
    "rf": RF_MODEL,
    "best": BEST_MODEL,
}


class GestureClassifier:

    def __init__(self, model_name=None):
        self.model_name = model_name or ACTIVE_MODEL
        path = MODEL_PATHS.get(self.model_name, SVM_MODEL)
        self.model = joblib.load(path)

    def predict(self, feature_vector):
        """
        Predict gesture ID and confidence for a single feature vector.

        Returns
        -------
        (gesture_id, confidence) tuple. confidence is None if the
        underlying model doesn't support predict_proba.
        """
        prediction = self.model.predict([feature_vector])[0]

        confidence = None
        try:
            probabilities = self.model.predict_proba([feature_vector])[0]
            confidence = float(np.max(probabilities))
        except Exception:
            pass

        return int(prediction), confidence

    def predict_topk(self, feature_vector, k=3):
        """
        Returns
        -------
        list of (gesture_id, probability) tuples, sorted by probability
        descending, at most `k` entries. Empty list if the underlying
        model doesn't support predict_proba.
        """
        try:
            probabilities = self.model.predict_proba([feature_vector])[0]
        except Exception:
            return []

        order = np.argsort(probabilities)[::-1][:k]
        return [(int(self.model.classes_[i]), float(probabilities[i])) for i in order]
