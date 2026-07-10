"""
feature_engineering.py

Converts raw MediaPipe landmarks into the normalized 63-dimensional feature
vector used for training and inference. This ordering is frozen -- changing
it invalidates the trained models in models/.
"""

import numpy as np


class FeatureEngineer:

    @staticmethod
    def normalize(landmark_list):
        """
        Translate landmarks relative to the wrist and scale by the
        wrist-to-middle-MCP (landmark 9) distance.

        Parameters
        ----------
        landmark_list : sequence of MediaPipe landmarks (21 entries)

        Returns
        -------
        numpy.ndarray
            63-dimensional feature vector.
        """
        landmarks = np.array([[lm.x, lm.y, lm.z] for lm in landmark_list])

        wrist = landmarks[0]
        translated = landmarks - wrist

        scale = np.linalg.norm(translated[9])
        if scale == 0:
            scale = 1e-6

        normalized = translated / scale
        return normalized.flatten()

    # Alias kept for readability at call sites that follow the Bible's
    # extract_features() naming.
    extract_features = normalize
