import numpy as np

from app.mediapipe.core.feature_engineering import FeatureEngineer


class FakeLandmark:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


def _make_landmarks(coords):
    return [FakeLandmark(*c) for c in coords]


def test_normalize_returns_63_values():
    coords = [(0.1 * i, 0.2 * i, 0.0) for i in range(21)]
    landmarks = _make_landmarks(coords)

    features = FeatureEngineer.normalize(landmarks)

    assert features.shape == (63,)


def test_normalize_is_translation_invariant():
    coords_a = [(0.1 * i, 0.2 * i, 0.05 * i) for i in range(21)]
    coords_b = [(x + 0.3, y + 0.3, z) for x, y, z in coords_a]

    features_a = FeatureEngineer.normalize(_make_landmarks(coords_a))
    features_b = FeatureEngineer.normalize(_make_landmarks(coords_b))

    assert np.allclose(features_a, features_b, atol=1e-6)


def test_normalize_wrist_is_origin():
    coords = [(0.1 * i, 0.2 * i, 0.0) for i in range(21)]
    landmarks = _make_landmarks(coords)

    features = FeatureEngineer.normalize(landmarks).reshape(21, 3)

    assert np.allclose(features[0], [0.0, 0.0, 0.0])


def test_normalize_handles_zero_scale_without_crashing():
    # All landmarks identical -> scale would be zero without the epsilon guard.
    coords = [(0.5, 0.5, 0.5)] * 21
    landmarks = _make_landmarks(coords)

    features = FeatureEngineer.normalize(landmarks)

    assert features.shape == (63,)
    assert np.all(np.isfinite(features))
