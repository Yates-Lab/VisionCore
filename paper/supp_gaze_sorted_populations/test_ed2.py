import importlib.util

import numpy as np
import pytest


def test_population_uses_original_trial_ids_in_author_order():
    name = "paper.supp_gaze_sorted_populations.figure"
    assert importlib.util.find_spec(name) is not None, "ED2 generator is missing"
    from paper.supp_gaze_sorted_populations.figure import population_payload

    example = {
        "subject": "Allen",
        "date": "2022-02-16",
        "trials_to_show_set1": [85, 89],
        "trials_to_show_set2": [159, 72],
    }
    data = {
        "robs": np.zeros((5, 105, 2)),
        "eyepos": np.zeros((5, 105, 2)),
        "trial_ids": np.array([72, 84, 85, 159, 89]),
        "spike_times_trials": [[[], []]] * 5,
        "trial_t_bins": np.zeros((5, 105)),
    }
    payload = population_payload(data, example)
    assert payload["iix"].tolist() == [2, 4, 3, 0]
    assert payload["clusters"].tolist() == [0, 0, 1, 1]
    assert (payload["plot_start_time"], payload["plot_end_time"]) == (0, 96)
    with pytest.raises(ValueError, match="not found after cleanup: \\[88\\]"):
        population_payload(data, dict(example, trials_to_show_set1=[88]))


def test_source_population_cohorts_match_submitted_raster_block_sizes():
    from paper.supp_gaze_sorted_populations import figure

    cohorts = getattr(figure, "population_cohorts", None)
    assert cohorts is not None, "missing ED2 author cohorts"
    counts = [len(cohorts()[ex["date"]]) for ex in figure.EXAMPLES]
    assert counts == [120, 156, 139, 182]
    assert 20 in cohorts()["2022-02-16"]
    assert 23 not in cohorts()["2022-02-24"]
