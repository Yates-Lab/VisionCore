"""Adapted from the original ED3 diagnostic and preview tests."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class ReproductionTests(unittest.TestCase):
    def test_help_does_not_create_default_output_directories(self):
        with TemporaryDirectory() as tmp:
            env = dict(
                os.environ,
                **{
                    f"VISIONCORE_{kind}_DIR": str(Path(tmp) / kind)
                    for kind in ("CACHE", "FIGURES", "STATS")
                },
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "paper.supp_twin_saccade_modulation.ed3",
                    "--help",
                ],
                env=env,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("components", result.stdout)
            self.assertIn("assemble", result.stdout)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_components_refuses_wrong_checkpoint_before_loading_data_or_writing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "incorrect.ckpt"
            checkpoint.write_bytes(b"not the selected checkpoint")
            out = root / "output"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "paper.supp_twin_saccade_modulation.ed3",
                    "components",
                    "--data-root",
                    tmp,
                    "--checkpoint",
                    str(checkpoint),
                    "--session",
                    "Logan_2020-02-29",
                    "--out",
                    str(out),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("checkpoint SHA-256 differs", result.stderr)
            self.assertFalse(out.exists())

    def test_trials_bootstrap_retains_all_events_and_native_bins(self):
        from paper.supp_twin_saccade_modulation.ed3 import bootstrap_raw

        effects = {"gain": np.array([[1.0, 11.0], [3.0, 13.0], [9.0, 19.0]])}
        trials = np.array([1, 1, 2])
        means, intervals = bootstrap_raw(effects, trials, seed=7)
        np.testing.assert_array_equal(means["gain"], [13 / 3, 43 / 3])
        np.testing.assert_array_equal(intervals["gain"], [[2, 12], [9, 19]])

    def test_frozen_heatmap_breaks_peak_ties_by_csv_cid(self):
        from paper.supp_twin_saccade_modulation.ed3 import order_population

        rows = [{"session": "example", "cid": cid} for cid in (7, 11)]
        gain = np.array([[2.0, 1.0], [3.0, 1.0]])
        ordered, sorted_gain, _ = order_population(rows, gain, gain, np.array([0, 4]))
        self.assertEqual([row["cid"] for row in ordered], [11, 7])
        np.testing.assert_array_equal(sorted_gain, gain[::-1])

    def test_tampered_cache_rejected_before_loading(self):
        from paper.supp_twin_saccade_modulation.analysis import (
            CHECKPOINT_SHA256,
            sha256,
        )
        from paper.supp_twin_saccade_modulation.ed3 import (
            CONFIG_SHA256,
            checked_components,
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = "Logan_2020-02-29"
            folder = root / "components" / session
            folder.mkdir(parents=True)
            results = folder / "results.json"
            results.write_text("{}")
            files = {
                "fixrsvp": root / "fixrsvp.dset",
                "saccades": root / "saccades.json",
            }
            for path in files.values():
                path.touch()
            path = folder / "components.npz"
            path.write_bytes(b"original")
            (folder / "manifest.json").write_text(
                json.dumps(
                    {
                        "session": session,
                        "checkpoint_sha256": CHECKPOINT_SHA256,
                        "selected_config_sha256": CONFIG_SHA256,
                        "source_hashes": {
                            key: sha256(value) for key, value in files.items()
                        },
                        "components_sha256": sha256(path),
                        "results_sha256": sha256(results),
                    }
                )
            )
            self.assertEqual(checked_components(folder, session, files), path)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "components SHA-256"):
                checked_components(folder, session, files)


def sample(n=30):
    t = np.arange(n) / 240
    a = {
        "times": t,
        "trial_ids": np.zeros(n, int),
        "cids": np.array([98]),
        "robs": np.ones((n, 1)),
        "dfs": np.ones((n, 1)),
        "r0": np.zeros((n, 1)),
        "rfull": np.zeros((n, 1)),
        "r_gain": np.zeros((n, 1)),
        "r_additive": np.zeros((n, 1)),
    }
    return a


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        from paper.supp_twin_saccade_modulation import ed3_diagnostic

        self.diagnostic = ed3_diagnostic

    def test_complete_valid_windows_and_all_finite_onsets(self):
        a = sample()
        a["trial_ids"][15:] = 1
        a["dfs"][7, 0] = 0
        eye = np.ones(30, bool)
        eye[12] = False
        detections = [
            {"start_time": 5 / 240},
            {"start_time": 8 / 240},
            {"start_time": 20 / 240},
            {"start_time": float("nan")},
        ]
        mapped = self.diagnostic.map_onsets(a["times"], a["trial_ids"], detections)
        self.assertEqual(mapped.tolist(), [5, 8, 20])  # no endpoints or amplitude gate
        windows, indices = self.diagnostic.event_support(
            a, eye, detections, 0, pre=2, post=2
        )
        self.assertEqual(indices.tolist(), [2])
        self.assertEqual(windows.tolist(), [[18, 19, 20, 21, 22]])

    def test_convolution_uses_physical_lag_when_bins_missing_inside_trial(self):
        times = np.array([0, 1, 2, 4, 5]) / 240
        result = self.diagnostic.place_kernel(
            5,
            np.zeros(5, int),
            np.array([1]),
            np.array([1.0, 2.0, 3.0, 4.0]),
            pre=1,
            times=times,
        )
        np.testing.assert_array_equal(result, [1, 2, 3, 0, 0])

    def test_trial_disjoint_kernel_scores_full_series_including_no_event_bins(self):
        n = 60
        a = sample(n)
        a["trial_ids"][30:] = 1
        a["times"][30:] += 1
        kernel = np.array([1.0, 2.0, 3.0])
        onsets = [0, 12, 30, 42]  # boundary events cannot train
        for center in onsets:
            lo = 0 if center < 30 else 30
            hi = lo + 30
            for lag, val in zip((-1, 0, 1), kernel):
                if lo <= center + lag < hi:
                    a["rfull"][center + lag, 0] += val / 240
        events = [{"start_time": a["times"][i]} for i in onsets]
        result = self.diagnostic.cross_validated(
            a, np.ones(n, bool), events, 0, pre=1, post=1, max_folds=2
        )
        self.assertEqual(result["folds"], 2)
        self.assertEqual(result["n_complete_events"], 2)
        self.assertEqual(result["n_mapped_onsets"], 4)
        self.assertEqual(result["n_scored_bins"], 60)
        self.assertAlmostEqual(result["score"], 1.0, places=6)
        from paper.supp_twin_saccade_modulation.decomposition import valid_event_windows

        precomputed, _ = valid_event_windows(
            a["times"], a["trial_ids"], np.ones(n, bool), a["times"][onsets], 1, 1
        )
        faster = self.diagnostic.cross_validated(
            a,
            np.ones(n, bool),
            events,
            0,
            pre=1,
            post=1,
            max_folds=2,
            base_windows=precomputed,
            mapped_onsets=np.array(onsets),
        )
        self.assertEqual(faster["score"], result["score"])
        self.assertEqual(result["actual"].shape, (60,))
        self.assertAlmostEqual(result["prediction"][25], 0.0)

    def test_same_native_bin_detections_count_as_overlapping_events(self):
        a = sample(60)
        a["trial_ids"][30:] = 1
        a["times"][30:] += 1
        events = [{"start_time": a["times"][i]} for i in (12, 12, 42)]
        result = self.diagnostic.cross_validated(
            a, np.ones(60, bool), events, 0, pre=1, post=1, max_folds=2
        )
        self.assertEqual(result["n_overlapping_complete_events"], 2)

    def test_overlap_count_uses_elapsed_time_not_indices_across_gap(self):
        a = sample(60)
        a["trial_ids"][30:] = 1
        a["times"][30:] += 1
        a["times"][16:30] += 1
        a["times"][30:] += 1
        # Incomplete onset across gap must not count as overlap of complete event.
        events = [{"start_time": a["times"][i]} for i in (13, 16, 42)]
        result = self.diagnostic.cross_validated(
            a, np.ones(60, bool), events, 0, pre=1, post=2, max_folds=2
        )
        self.assertEqual(result["n_overlapping_complete_events"], 0)

    def test_heldout_trial_never_trains_its_own_kernel(self):
        a = sample(60)
        a["trial_ids"][30:] = 1
        a["times"][30:] += 1
        a["rfull"][12, 0] = 1 / 240
        a["rfull"][42, 0] = 4 / 240
        events = [{"start_time": a["times"][i]} for i in (12, 42)]
        result = self.diagnostic.cross_validated(
            a, np.ones(60, bool), events, 0, pre=1, post=1, max_folds=2
        )
        self.assertAlmostEqual(result["prediction"][12], 4.0)
        self.assertAlmostEqual(result["prediction"][42], 1.0)
        self.assertLess(result["score"], 0)

    def test_nonconstant_baseline_and_insufficient_trial_support(self):
        a = sample()
        a["rfull"][5, 0] = 1 / 240
        result = self.diagnostic.cross_validated(
            a, np.ones(30, bool), [{"start_time": a["times"][5]}], 0, pre=1, post=1
        )
        self.assertEqual(result["status"], "insufficient_event_trials")
        self.assertTrue(np.isnan(result["score"]))
