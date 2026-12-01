"""Reproduce ED3 session components and plot arrays from processed FIXRSVP inputs.

Adapted from the September 2026 ED3 diagnostic, complete-cohort revision and
A–H / three-bin previews; reuses the manuscript's inference and figure math.
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

LOGAN = ("Logan_2020-02-29", "Logan_2020-03-06")
SESSION, CID = "Allen_2022-04-06", 98
SEED = 20260928 + sum(map(ord, SESSION)) * 1000 + CID
CONFIG = "paper/model_selection/configs/multi_240_long_split3_dekel35_allgratings.yaml"
CONFIG_SHA256 = "98d6c2f7e52fb5f933e780d4bbd2662b10004e0097efa3169ca110866f5cdd49"
COHORT = "complete_725_units.csv"
SUMMARY = "complete_725_summary.json"
PATHWAYS = {"gain": "r_gain", "additive": "r_additive"}


def cohort_ids():
    """Use only the approved Figure 4-derived (session, CID) membership."""
    from manuscript.render_extended_fig3 import DATA, HASHES
    from paper.supp_twin_saccade_modulation.analysis import sha256

    path = DATA / COHORT
    if sha256(path) != HASHES[COHORT]:
        raise ValueError("frozen ED3 cohort CSV changed")
    with path.open() as stream:
        ids = [(row["session"], int(row["cid"])) for row in csv.DictReader(stream)]
    sessions = defaultdict(list)
    for session, cid in sorted(ids):
        sessions[session].append(cid)
    if (
        len(ids) != 725
        or len(set(ids)) != 725
        or len(sessions) != 15
        or [len(sessions[s]) for s in LOGAN] != [15, 4]
    ):
        raise ValueError(
            "expected 725 distinct manuscript units in 15 sessions, including 19 Logan additions"
        )
    return sessions


def checked_components(folder, session, files):
    """Validate original, recovered Logan, or freshly generated component caches."""
    from paper.supp_twin_saccade_modulation.analysis import (
        CHECKPOINT_SHA256,
        read_json,
        sha256,
    )

    manifest = read_json(folder / "manifest.json")
    # Original caches record checkpoint/config first under machine-specific path keys.
    historical = list(manifest.get("inputs", {}).values())
    checkpoint = historical[0] if historical else manifest.get("checkpoint_sha256")
    config = historical[1] if historical else manifest.get("selected_config_sha256")
    if (
        manifest["session"] != session
        or checkpoint != CHECKPOINT_SHA256
        or config != CONFIG_SHA256
    ):
        raise ValueError(
            f"{session}: component session, checkpoint or configuration differs"
        )
    if manifest["source_hashes"] != {key: sha256(path) for key, path in files.items()}:
        raise ValueError(
            f"{session}: processed FIXRSVP or detector source SHA-256 differs"
        )
    path = folder / "components.npz"
    if sha256(path) != manifest["components_sha256"]:
        raise ValueError(f"{session}: components SHA-256 differs")
    if sha256(folder / "results.json") != manifest["results_sha256"]:
        raise ValueError(f"{session}: results SHA-256 differs")
    return path


def generate_components(args):
    from paper.supp_twin_saccade_modulation.analysis import (
        CHECKPOINT_SHA256,
        RATE,
        save_json,
        session_inputs,
        sha256,
    )
    from VisionCore.paths import VISIONCORE_ROOT

    checkout_config = VISIONCORE_ROOT / CONFIG
    if sha256(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("checkpoint SHA-256 differs from the selected model")
    if sha256(checkout_config) != CONFIG_SHA256:
        raise ValueError("dataset configuration SHA-256 differs from the selected run")
    cohort = cohort_ids()
    chosen = sorted(set(args.session))
    sources = {}
    for session in chosen:
        if session not in cohort:
            raise ValueError(f"{session}: not an ED3 manuscript session")
        if (args.out / session).exists():
            raise FileExistsError(
                f"{args.out / session}: refusing to overwrite a session cache"
            )
        paths = session_inputs({"data": args.data_root}, session)
        sources[session] = {key: sha256(path) for key, path in paths.items()}

    # DataYatesV1's pinned upstream version needs the documented portability patch
    # off the lab hosts, or for a processed-only release without MATLAB structs.
    os.environ["DATAYATESV1_PROCESSED_DIR"] = str(args.data_root.resolve())
    if args.mat_root:
        os.environ["DATAYATESV1_MAT_DIR"] = str(args.mat_root.resolve())
    else:
        os.environ.pop("DATAYATESV1_MAT_DIR", None)
    import torch
    from DataYatesV1.utils import io

    io.PROCESSED_DIR = args.data_root.resolve()
    if args.mat_root:  # Also works with the unpatched registry on supported lab hosts.
        io.MAT_DIR = args.mat_root.resolve()
    elif io.MAT_DIR is not None:
        raise ValueError(
            "use the documented DataYatesV1 portability patch or supply --mat-root"
        )

    from paper.supp_twin_saccade_modulation.compute import extract
    from training import MultiDatasetModel

    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0" or not torch.cuda.is_available():
        raise ValueError("component inference requires CUDA and NVIDIA_TF32_OVERRIDE=0")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = torch.load(
        args.checkpoint, weights_only=False, map_location="cpu", mmap=True
    )
    snapshot = checkpoint["hyper_parameters"]["dataset_cids"]
    for session in chosen:
        if not set(cohort[session]).issubset(set(snapshot[session])):
            raise ValueError(
                f"{session}: manuscript CID absent from the checkpoint snapshot"
            )
    del checkpoint
    model = MultiDatasetModel.load_from_checkpoint(
        args.checkpoint,
        strict=True,
        map_location="cpu",
        pretrained_checkpoint=None,
        cfg_dir=str(checkout_config),
    )
    model.model.to("cuda:0").eval()
    for session in chosen:
        arrays, report = extract(
            model, session, np.asarray(snapshot[session], int), {"data": args.data_root}
        )
        folder = args.out / session
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "components.npz"
        np.savez_compressed(path, **arrays)
        save_json(folder / "results.json", report)
        save_json(
            folder / "manifest.json",
            {
                "session": session,
                "checkpoint_sha256": CHECKPOINT_SHA256,
                "selected_config_sha256": CONFIG_SHA256,
                "source_hashes": sources[session],
                "components_sha256": sha256(path),
                "results_sha256": sha256(folder / "results.json"),
                "model": "NO_PHASE_R1_s201",
                "rate_hz": RATE,
                "calibration": "none",
                "checkpoint_dataset_cids": list(map(int, snapshot[session])),
                "manuscript_cids": cohort[session],
            },
        )
        print(
            f"{session}: {len(arrays['times'])} native bins, {len(arrays['cids'])} checkpoint CIDs",
            flush=True,
        )
        del arrays


def input_session(files, a):
    import torch

    raw = torch.load(
        files["fixrsvp"], weights_only=False, mmap=True, map_location="cpu"
    )["covariates"]
    times = raw["t_bins"].numpy()
    trials = raw["trial_inds"].numpy().ravel()
    eye = np.isfinite(raw["eyepos"].numpy()).all(1) & (raw["dpi_valid"].numpy() != 0)
    if not (
        np.array_equal(times, a["times"])
        and np.array_equal(trials, a["trial_ids"])
        and np.array_equal(raw["psth_inds"].numpy(), a["psth_indices"])
        and np.array_equal(raw["robs"].numpy()[:, a["cids"]], a["robs"])
    ):
        raise ValueError(
            f"{files['fixrsvp']}: source/cache time, trials, PSTH or CID observations differ"
        )
    return times, trials, eye, json.loads(files["saccades"].read_text())


def bootstrap_raw(effects, trials, seed=SEED, draws=400):
    """Sample trials, preserving all their complete raw event windows."""
    trials = np.asarray(trials)
    if len(trials) == 0 or any(
        len(values) != len(trials) for values in effects.values()
    ):
        raise ValueError("effects need at least one event and matched trial IDs")
    unique = np.unique(trials)
    rng = np.random.default_rng(seed)
    means = {key: values.mean(0) for key, values in effects.items()}
    replicates = {key: [] for key in effects}
    for _ in range(draws):
        sampled = rng.choice(unique, len(unique), replace=True)
        chosen = np.concatenate([np.flatnonzero(trials == trial) for trial in sampled])
        for key, values in effects.items():
            replicates[key].append(values[chosen].mean(0))
    return means, {
        key: np.percentile(values, [2.5, 97.5], axis=0)
        for key, values in replicates.items()
    }


def example_arrays(a, unit, detections, windows, event_ids):
    from paper.supp_twin_saccade_modulation.analysis import PRE, RATE
    from paper.supp_twin_saccade_modulation.figure import (
        check_trial_indices,
        matched_psth,
    )
    from paper.supp_twin_saccade_modulation.plot import unit_maps

    markers = [
        (float(d["start_time"]), eid)
        for eid, d in enumerate(detections)
        if np.isfinite(d.get("start_time", np.nan))
    ]
    maps = unit_maps(a, unit, markers)
    check_trial_indices(a, maps)
    if len(maps["trials"]) != 56 or not np.array_equal(
        maps["time_s"], np.arange(59, 193) / RATE
    ):
        raise ValueError("ED3 example trial crop differs")
    if len(windows) != 53:
        raise ValueError(f"expected 53 complete ED3 example events, got {len(windows)}")
    centers = windows[:, PRE]
    trials = a["trial_ids"][centers]
    effects = {
        name: (a[field][windows, unit] - a["r0"][windows, unit]) * RATE
        for name, field in PATHWAYS.items()
    }
    means, intervals = bootstrap_raw(effects, trials)
    raw = matched_psth(maps, bins=1)
    saved = dict(
        example_trial_ids=np.asarray(maps["trials"]),
        example_time_s=maps["time_s"],
        example_map_mask=maps["mask"],
        **{
            f"example_map_{key}": maps[key]
            for key in ("observed", "full", "gain", "additive")
        },
        example_marker_rows=np.asarray([x[0] for x in maps["markers"]], int),
        example_marker_times_s=np.asarray([x[1] for x in maps["markers"]], float),
        example_event_ids=event_ids,
        example_event_centers=centers,
        example_event_trial_ids=trials,
        **{
            f"example_psth_{key}": raw[key]
            for key in (
                "valid_trials",
                "observed_raw_hz",
                "predicted_raw_hz",
                "observed_std_hz",
                "predicted_std_hz",
            )
        },
        **{f"example_{name}_mean_hz": means[name] for name in PATHWAYS},
        **{f"example_{name}_bootstrap_95_hz": intervals[name] for name in PATHWAYS},
    )
    return saved, matched_psth(maps, bins=3)


def session_rows(session, cids, a, inputs):
    from paper.supp_twin_saccade_modulation.analysis import POST, PRE, RATE
    from paper.supp_twin_saccade_modulation.decomposition import valid_event_windows
    from paper.supp_twin_saccade_modulation.ed3_diagnostic import (
        cross_validated,
        map_onsets,
        unit_mask,
    )

    times, trials, eye, detections = inputs
    onsets = map_onsets(times, trials, detections)
    base, _ = valid_event_windows(times, trials, eye, times[onsets], PRE, POST)
    rows, gain, additive = [], [], []
    example = None
    for cid in cids:
        found = np.flatnonzero(a["cids"] == cid)
        if len(found) != 1:
            raise ValueError(
                f"{session} CID {cid}: missing or duplicated checkpoint readout"
            )
        unit = int(found[0])
        supported = np.all(unit_mask(a, eye, unit)[base], axis=1)
        windows = base[supported]
        if not len(windows):
            raise ValueError(f"{session} CID {cid}: no complete ED3 events")
        for name, accumulator in (("gain", gain), ("additive", additive)):
            accumulator.append(
                (
                    (a[PATHWAYS[name]][windows, unit] - a["r0"][windows, unit]) * RATE
                ).mean(0)
            )
        cv = cross_validated(
            a, eye, detections, unit, base_windows=base, mapped_onsets=onsets
        )
        rows.append(
            {
                "session": session,
                "cid": cid,
                "prediction_status": "cached",
                "raw_eye_only_complete_events": len(base),
                "mapped_onsets": len(onsets),
                "supported_events": len(windows),
                "event_trials": len(np.unique(trials[windows[:, PRE]])),
                "cv_score": float(cv["score"]) if np.isfinite(cv["score"]) else None,
                "cv_status": cv["status"],
                "cv_bins": cv["n_scored_bins"],
                "cv_folds": cv["folds"],
                "cv_sse": cv["sse"],
                "cv_baseline_sse": cv["baseline_sse"],
                "overlap_complete_events": cv["n_overlapping_complete_events"],
            }
        )
        if (session, cid) == (SESSION, CID):
            # Keep detector IDs in input order, including duplicate onsets in one bin.
            ids = defaultdict(deque)
            for eid, detection in enumerate(detections):
                for center in map_onsets(times, trials, [detection]):
                    ids[int(center)].append(eid)
            base_ids = np.asarray(
                [ids[int(center)].popleft() for center in base[:, PRE]], int
            )
            example = example_arrays(a, unit, detections, windows, base_ids[supported])
    return rows, gain, additive, example


def cohort_metrics(rows):
    """Per-unit descriptives; counts are unit-event windows, not unique detections."""
    scores = np.asarray([r["cv_score"] for r in rows if r["cv_score"] is not None])
    result = {
        "units": len(rows),
        "sessions": len({r["session"] for r in rows}),
        "supported_units": sum(r["supported_events"] >= 1 for r in rows),
        "zero_event_units": sum(r["supported_events"] == 0 for r in rows),
        "one_event_units": sum(r["supported_events"] == 1 for r in rows),
        "unit_event_windows": sum(r["supported_events"] for r in rows),
        "overlapping_unit_event_windows": sum(
            r["overlap_complete_events"] for r in rows
        ),
        "cv_status_counts": dict(Counter(r["cv_status"] for r in rows)),
        "score_denominator": len(scores),
        "score_positive": int(np.count_nonzero(scores > 0)),
        "score_negative": int(np.count_nonzero(scores < 0)),
    }
    if len(scores):
        result["score_median"] = float(np.median(scores))
        result["score_iqr"] = np.percentile(scores, [25, 75]).tolist()
    for name in PATHWAYS:
        for field, label in (
            ("absolute", "absolute_spikes"),
            ("balance", "signed_balance"),
        ):
            values = np.asarray(
                [r[f"{name}_{field}"] for r in rows if r[f"{name}_{field}"] is not None]
            )
            if len(values):
                result[f"{name}_{label}_denominator"] = len(values)
                result[f"{name}_median_{label}"] = float(np.median(values))
                result[f"{name}_{label}_iqr"] = np.percentile(values, [25, 75]).tolist()
                if field == "balance":
                    result[f"{name}_median_absolute_balance"] = float(
                        np.median(abs(values))
                    )
                    result[f"{name}_absolute_balance_iqr"] = np.percentile(
                        abs(values), [25, 75]
                    ).tolist()
    return result


def order_population(rows, gain, additive, lag):
    from paper.supp_twin_saccade_modulation.analysis import sort_population

    # The original ED3 preview sorted rows read back from CSV: tied CIDs were text.
    csv_rows = [dict(row, cid=str(row["cid"])) for row in rows]
    ordered, gain, additive = sort_population(csv_rows, gain, additive, lag)
    return [dict(row, cid=int(row["cid"])) for row in ordered], gain, additive


def assemble(args):
    from manuscript.render_extended_fig3 import statistics_tex
    from paper.supp_twin_saccade_modulation.analysis import (
        CHECKPOINT_SHA256,
        POST,
        PRE,
        RATE,
        save_json,
        session_inputs,
    )
    from paper.supp_twin_saccade_modulation.figure import integrated_effects
    from VisionCore.paths import VISIONCORE_ROOT

    if args.out.exists():
        raise FileExistsError(f"{args.out}: use a new output directory")
    lag = np.arange(-PRE, POST + 1) / RATE * 1000
    rows, gain, additive = [], [], []
    cohort = cohort_ids()
    for session, cids in cohort.items():
        source = (
            args.logan_sessions
            if session in LOGAN and args.logan_sessions
            else args.sessions
        )
        files = session_inputs({"data": args.data_root}, session)
        path = checked_components(source / session, session, files)
        with np.load(path, allow_pickle=False) as archive:
            a = {key: archive[key] for key in archive.files}
        np.testing.assert_allclose(a["event_lags_ms"], lag, rtol=0, atol=1e-9)
        rr, gg, aa, example = session_rows(session, cids, a, input_session(files, a))
        rows.extend(rr)
        gain.extend(gg)
        additive.extend(aa)
        if example is not None:
            saved, psth = example
        print(f"{session}: {len(cids)} units", flush=True)
        del a
    ordered, gain, additive = order_population(
        rows, np.stack(gain), np.stack(additive), lag
    )
    population = {
        "gain_hz": gain,
        "additive_hz": additive,
        "lags_ms": lag,
        "sessions": np.asarray([r["session"] for r in ordered]),
        "cids": np.asarray([r["cid"] for r in ordered]),
        "supported_events": np.asarray([r["supported_events"] for r in ordered]),
    }
    areas = integrated_effects(lag, gain, additive)
    # Ordered rows are copies; join their metrics back into the session/CID CSV order.
    by_id = {(r["session"], r["cid"]): r for r in rows}
    for j, row in enumerate(ordered):
        record = by_id[row["session"], row["cid"]]
        for name in PATHWAYS:
            p = float(areas[f"{name}_enhancing_area_spikes"][j])
            n = float(areas[f"{name}_suppressive_area_spikes"][j])
            record.update(
                {
                    f"{name}_{key}": value
                    for key, value in {
                        "positive": p,
                        "negative": n,
                        "absolute": p + n,
                        "signed": p - n,
                        "balance": (p - n) / (p + n) if p + n else None,
                    }.items()
                }
            )
    summary = cohort_metrics(rows)
    summary.update(
        previous_706=cohort_metrics([r for r in rows if r["session"] not in LOGAN]),
        added_19=cohort_metrics([r for r in rows if r["session"] in LOGAN]),
        selected_checkpoint_sha256=CHECKPOINT_SHA256,
        nonpositive_gain_peak_rows=sum(
            r["positive_gain_peak_ms"] is None for r in ordered
        ),
    )
    metadata = {
        "example_session": SESSION,
        "example_cid": CID,
        "example_bootstrap_seed": SEED,
        "example_bootstrap_draws": 400,
        "psth_smoothing_bins": 3,
        "psth_smoothing_ms": 3000 / RATE,
        "event_smoothing_bins": 0,
        "population_smoothing_bins": 0,
        "example_displayed_trials": len(saved["example_trial_ids"]),
        "example_complete_supported_events": len(saved["example_event_ids"]),
        "cohort_units": len(rows),
        "cohort_sessions": len(cohort),
    }
    stats = statistics_tex(saved, population, areas, metadata)
    plot = {**saved, **population, **areas}
    if args.check_frozen:
        check_frozen(
            plot,
            psth,
            rows,
            summary,
            stats,
            VISIONCORE_ROOT / "manuscript/extended_fig3_stats.tex",
        )
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "plot_inputs.npz", **plot)
    np.savez_compressed(args.out / "psth_three_bin.npz", **psth)
    with (args.out / COHORT).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.out / SUMMARY, summary)
    save_json(args.out / "metadata.json", metadata)
    (args.out / "extended_fig3_stats.tex").write_text(stats)
    print(stats, end="")


def check_frozen(plot, psth, rows, summary, stats, stats_reference):
    from manuscript.render_extended_fig3 import DATA, load_inputs

    load_inputs()  # Validate the manuscript's pinned reference digests before comparing.
    for name, actual in [("plot_inputs.npz", plot), ("psth_three_bin.npz", psth)]:
        with np.load(DATA / name, allow_pickle=False) as expected:
            if actual.keys() != set(expected.files):
                raise ValueError(f"{name}: array keys differ from frozen reference")
            for key, values in actual.items():
                if values.dtype.kind in "fc":
                    np.testing.assert_allclose(
                        values,
                        expected[key],
                        rtol=1e-6,
                        atol=1e-7,
                        equal_nan=True,
                        err_msg=f"{name}: {key}",
                    )
                else:
                    np.testing.assert_array_equal(
                        values, expected[key], err_msg=f"{name}: {key}"
                    )
        print(f"{name}: {len(actual)} arrays match frozen reference")
    with (DATA / COHORT).open() as stream:
        expected_rows = list(csv.DictReader(stream))
    if len(rows) != len(expected_rows):
        raise ValueError("ED3 CSV row count differs")
    for row, expected in zip(rows, expected_rows):
        if row.keys() != expected.keys():
            raise ValueError("ED3 CSV column names differ")
        for key, value in row.items():
            label = f"{row['session']} CID {row['cid']}: {key}"
            if isinstance(value, float):
                np.testing.assert_allclose(
                    value, float(expected[key]), rtol=1e-6, atol=1e-7, err_msg=label
                )
            elif ("" if value is None else str(value)) != expected[key]:
                raise ValueError(f"{label} differs from frozen CSV")

    def compare(actual, expected, key):
        if isinstance(actual, dict):
            for k, value in actual.items():
                compare(value, expected[k], f"{key}.{k}")
        elif isinstance(actual, (float, list)):
            np.testing.assert_allclose(
                actual, expected, rtol=1e-6, atol=1e-7, err_msg=key
            )
        elif actual != expected:
            raise ValueError(f"{key} differs from frozen summary")

    # The historical runtime, previous-diagnostic audit, and cache provenance
    # are not statistics and need not match for independently generated caches.
    compare(summary, json.loads((DATA / SUMMARY).read_text()), SUMMARY)
    if stats != stats_reference.read_text():
        raise ValueError(
            "regenerated ED3 statistics TeX differs from frozen manuscript"
        )
    print(
        f"{len(rows)} cohort rows, summary statistics and manuscript TeX match frozen references"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    components = commands.add_parser(
        "components", help="infer native components for specified ED3 sessions"
    )
    components.add_argument("--checkpoint", type=Path, required=True)
    components.add_argument(
        "--mat-root", type=Path, help="MATLAB structs, only for the legacy lab registry"
    )
    components.add_argument(
        "--session",
        action="append",
        required=True,
        help="repeat to select additional sessions",
    )
    assembly = commands.add_parser(
        "assemble", help="regenerate plot arrays and summary from session caches"
    )
    assembly.add_argument(
        "--sessions", type=Path, required=True, help="root of session cache directories"
    )
    assembly.add_argument(
        "--logan-sessions",
        type=Path,
        help="separate root for the two recovered Logan caches",
    )
    assembly.add_argument(
        "--check-frozen",
        action="store_true",
        help="compare arrays, CID rows and stats to the manuscript",
    )
    for command in (components, assembly):
        command.add_argument(
            "--data-root",
            type=Path,
            required=True,
            help="processed FIXRSVP session root",
        )
        command.add_argument(
            "--out",
            type=Path,
            required=True,
            help="scratch destination for new files only",
        )
    args = parser.parse_args()
    # Some existing imports create default output directories or Matplotlib caches.
    # Isolate those effects before importing any VisionCore or DataYatesV1 modules.
    with TemporaryDirectory(prefix="visioncore-ed3-") as scratch:
        for kind in ("CACHE", "FIGURES", "STATS"):
            os.environ[f"VISIONCORE_{kind}_DIR"] = str(Path(scratch) / kind)
        os.environ["MPLCONFIGDIR"] = str(Path(scratch) / "matplotlib")
        (generate_components if args.command == "components" else assemble)(args)


if __name__ == "__main__":
    main()
