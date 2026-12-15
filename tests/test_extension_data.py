from pathlib import Path

import pandas as pd

from qml_pr.experiments.representation import pilot_frame
from qml_pr.experiments.supervised import experiment_data, features

ROOT = Path(__file__).parents[1]


def test_documented_pilot_and_grouped_split(tmp_path):
    pilot = pilot_frame(ROOT)
    assert len(pilot) == pilot.pr_id.nunique() == 194
    assert pilot.label.nunique() == 5
    settings, frame, split = experiment_data(ROOT, {"limit_per_class": 8}, tmp_path, real=True)
    repositories = [set(frame.iloc[indices].repository) for indices in split.values()]
    for i in range(len(repositories)):
        for j in range(i):
            assert not repositories[i] & repositories[j]
    second = tmp_path / "second"
    second.mkdir()
    experiment_data(ROOT, {"limit_per_class": 8}, second, real=True)
    pd.testing.assert_frame_equal(pd.read_csv(second / "split.csv"), pd.read_csv(tmp_path / "split.csv"))
    frame.loc[split["test"], "title"] = "exclusivelytestsentinel"
    arrays, _, processor = features(settings, frame, split, 4)
    assert "exclusivelytestsentinel" not in processor["tfidf"].vocabulary_
    assert arrays["test"][0].shape == (len(split["test"]), 4)
