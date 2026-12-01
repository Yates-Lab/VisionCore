"""ED3 all-valid events and held-out score (original September 2026 ED3 diagnostic)."""

import numpy as np

from paper.supp_twin_saccade_modulation.analysis import RATE
from paper.supp_twin_saccade_modulation.decomposition import (
    shared_condition_mask,
    valid_event_windows,
)


def map_onsets(times, trials, detections):
    """Map every finite detector onset within half a native bin; no fit/amplitude gate."""
    times = np.asarray(times)
    trials = np.asarray(trials)
    dt = np.median(np.diff(times)[np.diff(trials) == 0])
    mapped = []
    for event in detections:
        onset = event.get("start_time", np.nan)
        if not np.isfinite(onset):
            continue
        right = np.searchsorted(times, onset)
        candidates = [i for i in (right - 1, right) if 0 <= i < len(times)]
        if candidates:
            i = min(candidates, key=lambda j: abs(times[j] - onset))
            if abs(times[i] - onset) <= dt / 2 + 1e-9:
                mapped.append(i)
    return np.asarray(mapped, dtype=int)


def unit_mask(a, eye, unit):
    return np.asarray(eye, bool) & shared_condition_mask(
        a["robs"][:, unit],
        a["dfs"][:, unit],
        *(a[k][:, unit] for k in ("r0", "rfull", "r_gain", "r_additive")),
    )


def event_support(a, eye, detections, unit, pre=24, post=48):
    """Complete unit-specific windows on eye, inference, observation, filter support."""
    indices = map_onsets(a["times"], a["trial_ids"], detections)
    windows, _ = valid_event_windows(
        a["times"],
        a["trial_ids"],
        unit_mask(a, eye, unit),
        a["times"][indices],
        pre,
        post,
    )
    # Windows preserve input order, including duplicates: pair by exact center index.
    lookup = {}
    for j, center in enumerate(indices):
        lookup.setdefault(int(center), []).append(j)
    kept = [lookup[int(center)].pop(0) for center in windows[:, pre]]
    return windows, np.asarray(kept, int)


def place_kernel(n, trials, onsets, kernel, pre, times=None):
    """Sum the fixed kernel on native lags, clipped to each onset's trial."""
    result = np.zeros(n, float)
    starts = np.r_[0, np.flatnonzero(np.diff(trials) != 0) + 1]
    stops = np.r_[starts[1:], n]
    for center in onsets:
        trial = np.searchsorted(starts, center, side="right") - 1
        if times is None:
            lo = max(starts[trial], center - pre)
            hi = min(stops[trial], center - pre + len(kernel))
            if lo < hi:
                result[lo:hi] += kernel[lo - (center - pre) : hi - (center - pre)]
        else:
            lo = np.searchsorted(times, times[center] - pre / RATE - 1e-9)
            hi = np.searchsorted(
                times,
                times[center] + (len(kernel) - pre - 1) / RATE + 1e-9,
                side="right",
            )
            lo, hi = max(lo, starts[trial]), min(hi, stops[trial])
            if lo < hi:
                offsets = (times[lo:hi] - times[center]) * RATE
                bins = np.rint(offsets).astype(int)
                valid = (
                    (abs(offsets - bins) < 0.01)
                    & (bins >= -pre)
                    & (bins < len(kernel) - pre)
                )
                result[np.arange(lo, hi)[valid]] += kernel[bins[valid] + pre]
    return result


def cross_validated(
    a,
    eye,
    detections,
    unit,
    pre=24,
    post=48,
    max_folds=5,
    base_windows=None,
    mapped_onsets=None,
):
    """Trial-disjoint mean-window kernel, train residual intercept, held-out full-series score."""
    trials = a["trial_ids"]
    centers = (
        map_onsets(a["times"], trials, detections)
        if mapped_onsets is None
        else mapped_onsets
    )
    if base_windows is None:
        windows, _ = event_support(a, eye, detections, unit, pre, post)
    else:
        windows = base_windows[np.all(unit_mask(a, eye, unit)[base_windows], axis=1)]
    complete = windows[:, pre]
    event_trials = np.unique(trials[complete])
    score = {
        "status": "ok",
        "score": float("nan"),
        "folds": 0,
        "n_complete_events": len(complete),
        "n_mapped_onsets": len(centers),
        "n_event_trials": len(event_trials),
        "n_scored_bins": 0,
        "n_overlapping_complete_events": 0,
        "prediction": np.full(len(trials), np.nan),
        "actual": (a["rfull"][:, unit] - a["r0"][:, unit]) * RATE,
        "sse": 0.0,
        "baseline_sse": 0.0,
    }
    for center in complete:
        if (
            np.count_nonzero(
                (trials[centers] == trials[center])
                & (
                    abs(a["times"][centers] - a["times"][center])
                    <= (pre + post) / RATE + 1e-9
                )
            )
            > 1
        ):
            score["n_overlapping_complete_events"] += 1
    if len(event_trials) < 2:
        score["status"] = "insufficient_event_trials"
        return score
    folds = min(max_folds, len(event_trials))
    score["folds"] = folds
    all_trials = np.unique(trials)
    # Spread event-bearing trials first, then distribute no-event trials deterministically.
    ordered = np.r_[event_trials, np.setdiff1d(all_trials, event_trials)]
    assignments = {t: j % folds for j, t in enumerate(ordered)}
    support = unit_mask(a, eye, unit)
    actual = score["actual"]
    for fold in range(folds):
        held = np.fromiter(
            (assignments[t] == fold for t in trials), bool, count=len(trials)
        )
        test = held & support
        train = ~held & support
        train_windows = windows[~held[complete]]
        if not len(train_windows) or not train.any() or not test.any():
            score["status"] = "insufficient_fold_support"
            continue
        kernel = actual[train_windows].mean(0)
        full = place_kernel(len(trials), trials, centers, kernel, pre, a["times"])
        intercept = (actual[train] - full[train]).mean()
        predicted = full[test] + intercept
        baseline = actual[train].mean()
        score["prediction"][test] = predicted
        score["n_scored_bins"] += int(test.sum())
        score["sse"] += float(np.sum((actual[test] - predicted) ** 2))
        score["baseline_sse"] += float(np.sum((actual[test] - baseline) ** 2))
    if score["status"] == "ok" and score["baseline_sse"] > 0:
        score["score"] = 1 - score["sse"] / score["baseline_sse"]
    elif score["status"] == "ok":
        score["status"] = "zero_baseline_variance"
    return score
