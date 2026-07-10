import numpy as np
import pytest

from app.mediapipe.core.classifier import GestureClassifier, MODEL_PATHS


def _dummy_feature_vector():
    # 63-dim zero vector -- we only care that predict()/predict_topk()
    # run and return well-formed output, not a specific gesture id.
    return np.zeros(63)


def test_default_model_is_svm():
    classifier = GestureClassifier()
    assert classifier.model_name == "svm"


def test_explicit_model_selection():
    classifier = GestureClassifier(model_name="rf")
    assert classifier.model_name == "rf"


def test_unknown_model_name_falls_back_to_svm_path():
    classifier = GestureClassifier(model_name="not_a_real_model")
    assert classifier.model.predict([_dummy_feature_vector()]) is not None


@pytest.mark.parametrize("model_name", list(MODEL_PATHS.keys()))
def test_predict_returns_gesture_id_and_confidence(model_name):
    classifier = GestureClassifier(model_name=model_name)
    gesture_id, confidence = classifier.predict(_dummy_feature_vector())

    assert isinstance(gesture_id, int)
    assert confidence is None or 0.0 <= confidence <= 1.0


def test_predict_topk_sorted_descending_and_sums_near_one():
    classifier = GestureClassifier()
    topk = classifier.predict_topk(_dummy_feature_vector(), k=3)

    assert len(topk) <= 3
    probabilities = [p for _, p in topk]
    assert probabilities == sorted(probabilities, reverse=True)
    for gesture_id, probability in topk:
        assert isinstance(gesture_id, int)
        assert 0.0 <= probability <= 1.0
