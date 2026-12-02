import importlib.util

import numpy as np


def test_segment_gaze_sort_uses_lag_and_rejects_microsaccade():
    name = "paper.supp_gaze_sorted_single_units.figure"
    assert importlib.util.find_spec(name) is not None, "ED1 generator is missing"
    from paper.supp_gaze_sorted_single_units.figure import compute_cell_payload

    eye = np.zeros((4, 101, 2))
    eye[:, :, 0] = np.array([0.2, -0.2, 0.0, 0.0])[:, None]
    eye[2, 3, 0] = 1.0
    eye[3, :, 1] = 1.0
    counts = np.zeros((4, 101, 1))
    counts[:, 17:29] = 1
    data = {
        "eyepos": eye,
        "robs": counts,
        "cids": [149],
        "spike_times_trials": [[[]]] * 4,
        "trial_t_bins": np.tile(np.arange(101) / 240, (4, 1)),
    }
    payload = compute_cell_payload(data, 149, 90.0, 2, {"image": np.zeros((3, 3)), "extent": (-1, 1, -1, 1)})
    segments = payload["segments"]
    assert [(segment["start"], segment["end"]) for segment in segments] == [
        (0, 5),
        *[(5 + 12 * i, 17 + 12 * i) for i in range(8)],
    ]
    assert segments[1]["iix"].tolist() == [1, 0]
    np.testing.assert_allclose(segments[1]["signed_proj"], [-0.2, 0.2])
    assert payload["example_segment_idx"] == 2


def test_legacy_gratings_bank_uses_positional_cids_without_metadata():
    from paper.supp_gaze_sorted_single_units import figure

    lookup = getattr(figure, "_orientations_by_cid", None)
    assert lookup is not None, "legacy gratings bank has no positional CID mapping"
    assert lookup({}, [90.0, 46.5]) == {0: 90.0, 1: 46.5}
    assert lookup({"cids": [11, 3]}, [90.0, 46.5]) == {11: 90.0, 3: 46.5}
