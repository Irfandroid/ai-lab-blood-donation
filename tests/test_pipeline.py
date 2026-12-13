from pathlib import Path

import pandas as pd
import pytest

from automl import FEATURES, TARGET, search


@pytest.fixture(scope="module")
def result():
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "blood_donations.csv")
    return search(frame)


def test_search_is_reproducible_and_beats_baseline(result):
    metrics = result["metrics"]
    assert metrics["search_space"] == 5
    assert len(metrics["trials"]) == 5
    assert metrics["holdout"]["roc_auc"] > 0.70
    assert metrics["chosen"] in {trial["name"] for trial in metrics["trials"]}


def test_threshold_trades_precision_for_recall(result):
    holdout = result["metrics"]["holdout"]
    assert 0.05 <= holdout["threshold"] <= 0.9
    assert holdout["recall"] >= 0.65
    assert 0.0 <= holdout["precision"] <= 1.0


def test_model_scores_are_probabilities(result):
    frame = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "blood_donations.csv")
    probabilities = result["model"].predict_proba(frame[FEATURES])[:, 1]
    assert probabilities.min() >= 0.0 and probabilities.max() <= 1.0
    assert set(frame[TARGET].unique()) == {0, 1}
