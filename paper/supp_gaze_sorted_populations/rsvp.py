"""Rebuild the two figures' 240 Hz fixRSVP inputs without either RSVP cache."""

from hashlib import sha256
from pathlib import Path

import numpy as np

DATASET_CONFIG = (
    Path(__file__).resolve().parents[2] / "experiments/dataset_configs/multi_basic_240_rsvp.yaml"
)
DT = 1 / 240

# Hashes of ED1's ordered CIDs (comma-separated decimal IDs) at 8662d68.
ED1_COHORT_SHA256 = {
    "Allen_2022-03-04": "64c04edac9ce06a78ef3db9bd1d554eef4ade9ac1f22e40754871b67ec227088",
    "Allen_2022-04-06": "31d5fe89a25a3c4a7191fb5305da4eee93ef264506bcf52aca7a753430e58f18",
    "Allen_2022-04-15": "07d5dd392266c1a4c6dd19ffcd8b8fb1245918ca738af5d4ae54025523651f1c",
}


def load_session(subject, date, *, population_cids=None):
    from eval import fixrsvp

    session = f"{subject}_{date}"
    if population_cids is None:
        dataset, config = fixrsvp.get_dataset_from_config(subject, date, str(DATASET_CONFIG))
        actual = sha256(",".join(map(str, config["cids"])).encode()).hexdigest()
        if actual != ED1_COHORT_SHA256[session]:
            raise ValueError(f"{session}: ordered CIDs differ from the ED1 cohort")
    else:
        from models.config_loader import load_dataset_configs
        from models.data import prepare_data

        config = next(c for c in load_dataset_configs(DATASET_CONFIG) if c["session"] == session)
        config["cids"] = population_cids
        dataset, _, config = prepare_data(config, strict=True)
        if list(config["cids"]) != population_cids:
            raise ValueError(f"{session}: loader changed the ordered ED2 CIDs")
        # The collator below reads the entire physical bank, not train/val sample indices.
        if len(dataset.dsets) != 1:
            raise ValueError(f"{session}: expected one physical fixRSVP bank")
    idx = dataset.inds[:, 0].unique().item()
    cids = list(config["cids"])
    if not fixrsvp._use_legacy_stim_path(config, dataset):
        raise ValueError(f"{session}: expected the 240 Hz submission config")

    trial_ids = np.unique(dataset.dsets[idx].covariates["trial_inds"].numpy())
    radius = 1.0
    robs, dfs, eye, stim, duration, images = fixrsvp.collate_fixrsvp_data(
        dataset, idx, radius, legacy_stim_path=True
    )
    del stim  # The original figure only uses gaze, spikes and trial identities.
    fixrsvp.validate_image_ids(images, dataset, idx)
    spikes, spans, times = fixrsvp.extract_spike_times_per_trial(dataset, idx, cids, radius, dt=DT)
    check_counts(session, spikes, spans, times, robs)
    robs, eye, trial_ids, spikes, spans, times = clean_trials(
        robs, dfs, eye, duration, images, trial_ids, spikes, spans, times
    )
    check_counts(session, spikes, spans, times, robs)
    return {
        "robs": robs,
        "eyepos": eye,
        "trial_ids": trial_ids,
        "cids": cids,
        "spike_times_trials": spikes,
        "trial_t_bins": times,
    }


def check_counts(session, spikes, spans, times, robs):
    from eval.fixrsvp import compare_spike_times_to_robs

    ok, mismatches = compare_spike_times_to_robs(spikes, spans, times, robs, dt=DT, verbose=False)
    if not ok:
        raise ValueError(f"{session}: {len(mismatches)} spike-time/count mismatches")


def clean_trials(robs, dfs, eye, duration, images, trial_ids, spikes, spans, times):
    from eval.fixrsvp import (
        align_image_ids,
        remove_below_fixation_threshold_trials,
        remove_duplicate_trials,
    )

    # Carry each original ID as a constant trial label in the optional aligned
    # side array. The same row masks and image shifts then apply to IDs and data.
    labels = np.broadcast_to(np.asarray(trial_ids, dtype=float)[:, None], images.shape)
    cleaned = remove_duplicate_trials(robs, dfs, eye, duration, images, spikes, spans, times, stim=labels)
    robs, dfs, eye, duration, images, spikes, spans, times, labels = cleaned
    cleaned = remove_below_fixation_threshold_trials(
        robs, dfs, eye, duration, images, 20, spikes, spans, times, stim=labels
    )
    robs, dfs, eye, duration, images, spikes, spans, times, labels = align_image_ids(
        *cleaned[:5],
        salvageable_mismatch_time_threshold=25,
        verbose=False,
        spike_times_trials=cleaned[5],
        trial_time_windows=cleaned[6],
        trial_t_bins=cleaned[7],
        dt=DT,
        stim=cleaned[8],
    )
    if not np.isfinite(labels[:, 0]).all():
        raise ValueError("A surviving fixation has no trial identity after alignment")
    return robs, eye, labels[:, 0].astype(int), spikes, spans, times
