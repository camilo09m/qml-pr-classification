from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from qml_pr.common import read_json
from qml_pr.data import (attach_final_labels, demo_dataset, fixed_split, input_text,
                         make_preprocessor, counts_from_codebook, read_raw)
from qml_pr.models import ClassicalMLP, QuantumClassifier, make_qnn, parameter_count
from qml_pr.training import sampled_inference, set_seed

ROOT = Path(__file__).resolve().parents[1]
CONFIG = read_json(ROOT / "configs/experimento.json")


def test_original_dataset_and_report_distribution():
    raw = read_raw(ROOT / "data/raw/ci_cd_pr_filtered.csv")
    book, counts = counts_from_codebook(ROOT / "data/raw/codebook.csv")
    assert len(raw) == 269 and len(book) == 19
    assert counts.to_dict() == CONFIG["expected_counts"]


def test_fixed_split_is_disjoint_and_reproduces_report_counts():
    data = demo_dataset(CONFIG["expected_counts"])
    train, test = fixed_split(data, CONFIG)
    assert len(train) == 215 and len(test) == 54
    assert not set(train) & set(test)
    assert data.iloc[test].label.value_counts().to_dict() == CONFIG["expected_test_counts"]


def test_preprocessor_does_not_fit_test_vocabulary():
    data = demo_dataset(CONFIG["expected_counts"])
    train, test = fixed_split(data, CONFIG)
    data.loc[test, "title"] = "heldoutuniquesentinel"
    processor = make_preprocessor(CONFIG)
    x_train = processor.fit_transform(input_text(data.iloc[train]))
    before = dict(processor.named_steps["tfidf"].vocabulary_)
    x_test = processor.transform(input_text(data.iloc[test]))
    assert "heldoutuniquesentinel" not in before
    assert processor.named_steps["tfidf"].vocabulary_ == before
    assert x_train.shape == (215, 4) and x_test.shape == (54, 4)


def test_review_evidence_is_never_used_as_input():
    data = demo_dataset({"F1": 1})
    data["review_body"] = "review_leakage_sentinel"
    data["Justificacion"] = "label_leakage_sentinel"
    assert "leakage_sentinel" not in input_text(data)[0]


def test_final_labels_join_by_id_and_map_codes(tmp_path):
    raw = demo_dataset({"F1": 1, "F2": 1}).drop(columns="label")
    labels = pd.DataFrame({"pr_id": raw.pr_id.iloc[::-1], "label": ["C12", "C04"]})
    path = tmp_path / "labels.csv"
    labels.to_csv(path, index=False)
    result = attach_final_labels(raw, path)
    assert result.pr_id.tolist() == raw.pr_id.tolist()
    assert result.label.tolist() == ["F1", "F2"]
    labels.loc[labels.index[0], "label"] = "unknown"
    labels.to_csv(path, index=False)
    with pytest.raises(ValueError, match="no reconocidas"):
        attach_final_labels(raw, path)


def test_partial_consensus_labels_are_rejected(tmp_path):
    raw = demo_dataset({"F1": 2}).drop(columns="label")
    path = tmp_path / "labels.csv"
    pd.DataFrame({"pr_id": raw.pr_id.iloc[:1], "label": ["F1"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="coincidir exactamente"):
        attach_final_labels(raw, path)


def test_qnn_gradients_match_finite_differences_and_inactive_phases():
    qnn = make_qnn(42)
    inputs = np.array([[0.4, -0.7, 0.2, 1.1]])
    weights = np.linspace(-0.4, 0.6, 8)
    gradients = qnn.backward(inputs, weights)[1][0]
    finite = np.empty((2, 8))
    for index in range(8):
        shift = np.zeros(8)
        shift[index] = 1e-5
        finite[:, index] = (qnn.forward(inputs, weights + shift)[0]
                            - qnn.forward(inputs, weights - shift)[0]) / 2e-5
    np.testing.assert_allclose(gradients, finite, atol=1e-6)
    np.testing.assert_allclose(gradients[:, [5, 7]], 0, atol=1e-8)
    assert np.any(np.abs(gradients[:, [0, 2, 4, 6]]) > 1e-3)
    assert parameter_count(ClassicalMLP()) == 25
    assert parameter_count(QuantumClassifier()) == 23


def test_sampled_observables_preserve_zi_iz_order():
    set_seed(42)
    model = QuantumClassifier(42)
    inputs = np.array([[0.2, 1.2, -0.6, 0.3], [1.5, -0.1, 0.6, 0.8]], dtype=np.float32)
    targets = np.array([0, 1], dtype=np.int64)
    with torch.no_grad():
        exact = model.quantum(torch.from_numpy(inputs)).numpy()
    assert np.max(np.abs(exact[:, 0] - exact[:, 1])) > 0.3
    report, predictions, probs, observed = sampled_inference(model, inputs, targets, shots=20000, seed=42)
    np.testing.assert_allclose(observed, exact, atol=0.025)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert report["total_shots"] == 40000 and len(predictions) == 2
