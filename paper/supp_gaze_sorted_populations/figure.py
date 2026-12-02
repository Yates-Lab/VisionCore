"""Regenerate ED2 from processed fixRSVP and the original trial identities.

Adapted from the author's generate_fig1_population_extended_tejas.py.
"""

import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .population_axes import (
    get_manual_trial_clusters,
    plot_population_eye_trace_axes,
    plot_population_raster_axis,
)
from .rsvp import DT, load_session

PANEL_A_SUBJECT = "Allen"
PANEL_A_DATE = "2022-02-16"
PANEL_A_TRIALS_TO_SHOW_SET1 = [85, 89, 154, 96]
PANEL_A_TRIALS_TO_SHOW_SET2 = [159, 131, 134, 72]
PANEL_A_GRAY_WINDOW_END_MS = 150

PANEL_B_SUBJECT = "Allen"
PANEL_B_DATE = "2022-02-24"
PANEL_B_TRIALS_TO_SHOW_SET1 = [151, 144, 132, 155]
PANEL_B_TRIALS_TO_SHOW_SET2 = [147, 88, 92, 77]
PANEL_B_GRAY_WINDOW_END_MS = 150

PANEL_C_SUBJECT = "Allen"
PANEL_C_DATE = "2022-04-08"
PANEL_C_TRIALS_TO_SHOW_SET1 = [68, 130, 156, 136]
PANEL_C_TRIALS_TO_SHOW_SET2 = [90, 146, 63, 141]
PANEL_C_GRAY_WINDOW_END_MS = 150

PANEL_D_SUBJECT = "Allen"
PANEL_D_DATE = "2022-04-06"
PANEL_D_TRIALS_TO_SHOW_SET1 = [109, 72, 97, 148]
PANEL_D_TRIALS_TO_SHOW_SET2 = [93, 76, 64, 63]
PANEL_D_GRAY_WINDOW_END_MS = 150

START_TIME = 46
END_TIME = 78
PADDING_BEFORE = 30
PADDING_AFTER = 30
DISPLAY_WINDOW_MS = (0.0, 400.0)
USE_BINS_X_AXIS = False
SHOW_PSTH = True
PSTH_BIN_MS = 5.0
SHOW_REAL_TRIAL_IDS = False  # False shows 1-4 within each set; True shows dataset trial IDs.
SHOW_GRAY_WINDOW = True
GRAY_WINDOW_START_MS = 0.0
GRAY_WINDOW_COLOR = "0.60"
GRAY_WINDOW_OPACITY = 0.90
GRAY_WINDOW_ZORDER = 30
OUTPUT_STEM = "fig1_population_extended_manual_examples"

FIGSIZE = (7.4, 8.6)
SESSION_TITLE_FONT_SIZE = 9.4
PANEL_LETTER_FONT_SIZE = 15.5
AXIS_LABEL_FONT_SIZE = 8.0
TICK_LABEL_FONT_SIZE = 7.0
RASTER_TICK_LABEL_FONT_SIZE = 7.5
EYE_TRACE_LINEWIDTH = 0.65
PSTH_LINEWIDTH = 0.9
RASTER_LINE_HEIGHT = 0.70
RASTER_LINE_WIDTH = 0.95
RASTER_TRIAL_DIVIDER_COLOR = "0.60"
RASTER_TRIAL_DIVIDER_LINEWIDTH = 0.40
RASTER_GROUP_DIVIDER_COLOR = "k"
RASTER_GROUP_DIVIDER_LINEWIDTH = 0.75

EXAMPLES = [
    {
        "subject": PANEL_A_SUBJECT,
        "date": PANEL_A_DATE,
        "trials_to_show_set1": PANEL_A_TRIALS_TO_SHOW_SET1,
        "trials_to_show_set2": PANEL_A_TRIALS_TO_SHOW_SET2,
        "gray_window_end_ms": PANEL_A_GRAY_WINDOW_END_MS,
        "title": f"{PANEL_A_SUBJECT} {PANEL_A_DATE}",
    },
    {
        "subject": PANEL_B_SUBJECT,
        "date": PANEL_B_DATE,
        "trials_to_show_set1": PANEL_B_TRIALS_TO_SHOW_SET1,
        "trials_to_show_set2": PANEL_B_TRIALS_TO_SHOW_SET2,
        "gray_window_end_ms": PANEL_B_GRAY_WINDOW_END_MS,
        "title": f"{PANEL_B_SUBJECT} {PANEL_B_DATE}",
    },
    {
        "subject": PANEL_C_SUBJECT,
        "date": PANEL_C_DATE,
        "trials_to_show_set1": PANEL_C_TRIALS_TO_SHOW_SET1,
        "trials_to_show_set2": PANEL_C_TRIALS_TO_SHOW_SET2,
        "gray_window_end_ms": PANEL_C_GRAY_WINDOW_END_MS,
        "title": f"{PANEL_C_SUBJECT} {PANEL_C_DATE}",
    },
    {
        "subject": PANEL_D_SUBJECT,
        "date": PANEL_D_DATE,
        "trials_to_show_set1": PANEL_D_TRIALS_TO_SHOW_SET1,
        "trials_to_show_set2": PANEL_D_TRIALS_TO_SHOW_SET2,
        "gray_window_end_ms": PANEL_D_GRAY_WINDOW_END_MS,
        "title": f"{PANEL_D_SUBJECT} {PANEL_D_DATE}",
    },
]


def population_payload(data, example):
    subject, date = example["subject"], example["date"]
    robs = data["robs"]
    trial_ids = data.get("trial_ids")
    if trial_ids is None:
        raise ValueError(f"{subject}_{date} did not return trial_ids")
    if len(trial_ids) != robs.shape[0]:
        raise ValueError(
            f"{subject}_{date} trial_ids length {len(trial_ids)} does not match robs trials {robs.shape[0]}"
        )

    iix, clusters = get_manual_trial_clusters(
        trial_ids,
        example["trials_to_show_set1"],
        example["trials_to_show_set2"],
        strict=True,
    )

    start_time = int(example.get("start_time", START_TIME))
    end_time = int(example.get("end_time", END_TIME))
    display_window_ms = example.get("display_window_ms", DISPLAY_WINDOW_MS)
    if display_window_ms is None:
        padding_before = int(example.get("padding_before", PADDING_BEFORE))
        padding_after = int(example.get("padding_after", PADDING_AFTER))
        plot_start_time = max(start_time - padding_before, 0)
        plot_end_time = min(end_time + padding_after, robs.shape[1])
    else:
        display_start_ms, display_end_ms = display_window_ms
        plot_start_time = max(int(round(display_start_ms / 1000.0 / DT)), 0)
        plot_end_time = min(int(round(display_end_ms / 1000.0 / DT)), robs.shape[1])

    return {
        "subject": subject,
        "date": date,
        "title": example.get("title", f"{subject} {date}"),
        "robs": robs,
        "eyepos": data["eyepos"],
        "spike_times_trials": data["spike_times_trials"],
        "trial_t_bins": data["trial_t_bins"],
        "trial_ids": trial_ids,
        "iix": iix,
        "clusters": clusters,
        "start_time": start_time,
        "end_time": end_time,
        "plot_start_time": plot_start_time,
        "plot_end_time": plot_end_time,
        "gray_window_end_ms": example.get("gray_window_end_ms", None),
    }


def _panel_rects(left, bottom, width, height):
    axis_left = left + width * 0.105
    axis_width = width * 0.875
    bottom_pad = height * 0.052
    eye_gap = height * 0.01
    eye_h = height * 0.083 if SHOW_PSTH else height * 0.09

    raster_bottom = bottom + bottom_pad
    if SHOW_PSTH:
        raster_h = height * 0.55
        raster_to_psth_gap = height * 0.026
        psth_h = height * 0.125
        psth_to_eye_gap = height * 0.022
        psth_bottom = raster_bottom + raster_h + raster_to_psth_gap
        el_bottom = psth_bottom + psth_h + psth_to_eye_gap
    else:
        raster_h = height * 0.68
        psth_h = 0
        psth_bottom = None
        eye_to_raster_gap = height * 0.028
        el_bottom = raster_bottom + raster_h + eye_to_raster_gap
    az_bottom = el_bottom + eye_h + eye_gap

    text_y = az_bottom + eye_h + height * 0.014

    return {
        "panel": [left, bottom, width, height],
        "az": [axis_left, az_bottom, axis_width, eye_h],
        "el": [axis_left, el_bottom, axis_width, eye_h],
        "psth": [axis_left, psth_bottom, axis_width, psth_h] if SHOW_PSTH else None,
        "raster": [axis_left, raster_bottom, axis_width, raster_h],
        "title": (axis_left, text_y),
        "letter": (left + width * 0.005, text_y - height * 0.001),
    }


def _extended_panel_rects():
    left_margin = 0.035
    right_margin = 0.015
    col_gap = 0.04
    top_margin = 0.025
    bottom_margin = 0.045
    row_gap = 0.045

    panel_w = (1 - left_margin - right_margin - col_gap) / 2
    panel_h = (1 - top_margin - bottom_margin - row_gap) / 2

    rects = []
    for row in range(2):
        for col in range(2):
            left = left_margin + col * (panel_w + col_gap)
            bottom = 1 - top_margin - (row + 1) * panel_h - row * row_gap
            rects.append(_panel_rects(left, bottom, panel_w, panel_h))
    return rects


def _style_panel_axes(ax_az, ax_el, ax_raster, ax_psth=None):
    for ax in (ax_az, ax_el):
        ax.set_yticks([-0.5, 0, 0.5])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.labelpad = 2
        ax.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE, length=3, width=0.8, direction="in")
        ax.tick_params(axis="x", bottom=False, top=False, labelbottom=False)

    if ax_psth is not None:
        ax_psth.spines["top"].set_visible(False)
        ax_psth.spines["right"].set_visible(False)
        ax_psth.yaxis.labelpad = 4
        ax_psth.tick_params(axis="both", labelsize=TICK_LABEL_FONT_SIZE, length=3, width=0.8, direction="in")
        ax_psth.tick_params(axis="x", bottom=False, top=False, labelbottom=False)

    ax_raster.spines["top"].set_visible(False)
    ax_raster.spines["right"].set_visible(False)
    ax_raster.xaxis.labelpad = 2
    ax_raster.yaxis.labelpad = 4
    ax_raster.tick_params(
        axis="x",
        labelbottom=True,
        bottom=True,
        top=False,
        length=3,
        width=0.8,
        direction="out",
        labelsize=TICK_LABEL_FONT_SIZE,
    )
    ax_raster.tick_params(axis="y", labelsize=RASTER_TICK_LABEL_FONT_SIZE, length=0, width=0.8, pad=3)


def _draw_panel_gray_window(fig, axes, window_end_ms):
    if not SHOW_GRAY_WINDOW or window_end_ms is None:
        return

    base_ax = axes["raster"]
    x0, x1 = base_ax.get_xlim()
    start_ms = max(float(GRAY_WINDOW_START_MS), min(x0, x1))
    end_ms = min(float(window_end_ms), max(x0, x1))
    if end_ms <= start_ms:
        return

    fig_transform = fig.transFigure.inverted()
    x_start = fig_transform.transform(base_ax.transData.transform((start_ms, 0)))[0]
    x_end = fig_transform.transform(base_ax.transData.transform((end_ms, 0)))[0]

    panel_axes = [axes[key] for key in ("az", "el", "psth", "raster") if axes.get(key) is not None]
    axis_boxes = [ax.get_position() for ax in panel_axes]
    y_bottom = min(box.y0 for box in axis_boxes)
    y_top = max(box.y1 for box in axis_boxes)

    fig.add_artist(
        Rectangle(
            (x_start, y_bottom),
            x_end - x_start,
            y_top - y_bottom,
            transform=fig.transFigure,
            facecolor=GRAY_WINDOW_COLOR,
            edgecolor="none",
            alpha=GRAY_WINDOW_OPACITY,
            zorder=GRAY_WINDOW_ZORDER,
            clip_on=False,
        )
    )


def _draw_raster_group_divider(fig, ax, payload, gap):
    clusters = np.asarray(payload["clusters"], dtype=int)
    n_cluster0 = int(np.sum(clusters == 0))
    n_cluster1 = int(np.sum(clusters == 1))
    if n_cluster0 <= 0 or n_cluster1 <= 0:
        return

    num_cells = int(payload["robs"].shape[2])
    divider_y = n_cluster0 * (num_cells + gap) - gap / 2
    x0, x1 = ax.get_xlim()
    fig_transform = fig.transFigure.inverted()
    left = fig_transform.transform(ax.transData.transform((x0, divider_y)))
    right = fig_transform.transform(ax.transData.transform((x1, divider_y)))
    fig.add_artist(
        Line2D(
            [left[0], right[0]],
            [left[1], right[1]],
            transform=fig.transFigure,
            color=RASTER_GROUP_DIVIDER_COLOR,
            linewidth=RASTER_GROUP_DIVIDER_LINEWIDTH,
            solid_capstyle="butt",
            zorder=GRAY_WINDOW_ZORDER + 1,
        )
    )


def _trials_by_cluster(payload):
    iix = np.asarray(payload["iix"], dtype=int)
    clusters = np.asarray(payload["clusters"], dtype=int)
    set1 = [int(iix[i]) for i in range(len(iix)) if clusters[i] == 0]
    set2 = [int(iix[i]) for i in range(len(iix)) if clusters[i] == 1]
    return set1, set2


def _raster_trial_labels(payload):
    if SHOW_REAL_TRIAL_IDS:
        return payload["trial_ids"], True, "Trial ID"

    labels = np.asarray(payload["trial_ids"], dtype=int).copy()
    iix = np.asarray(payload["iix"], dtype=int)
    clusters = np.asarray(payload["clusters"], dtype=int)
    for cluster_id in (0, 1):
        k = 1
        for local_idx, trial_idx in enumerate(iix):
            if int(clusters[local_idx]) != cluster_id:
                continue
            labels[int(trial_idx)] = k
            k += 1
    return labels, True, "Trial"


def _trial_spike_times_in_window(spike_times_trial, t_bins_trial, start_bin, end_bin):
    t_bins = np.asarray(t_bins_trial)
    valid = ~np.isnan(t_bins)
    if not np.any(valid):
        return np.array([])

    valid_t_bins = t_bins[valid]
    fix_onset = valid_t_bins[0] - DT / 2
    win_start_s = start_bin * DT
    win_end_s = end_bin * DT
    all_t = []

    for cell_spikes in spike_times_trial:
        cell_spikes = np.atleast_1d(np.asarray(cell_spikes))
        if cell_spikes.size == 0:
            continue
        rel = cell_spikes - fix_onset
        mask = (rel >= win_start_s) & (rel < win_end_s)
        if np.any(mask):
            all_t.append(rel[mask])

    return np.concatenate(all_t) if all_t else np.array([])


def _cluster_psth(payload, trials, start_time, end_time, bin_ms=PSTH_BIN_MS):
    spike_times = payload["spike_times_trials"]
    t_bins = payload["trial_t_bins"]
    n_cells = payload["robs"].shape[2]

    bin_s = bin_ms / 1000.0
    win_start_s = start_time * DT
    win_end_s = end_time * DT
    edges = np.arange(win_start_s, win_end_s + bin_s / 2, bin_s)
    centers_ms = (0.5 * (edges[:-1] + edges[1:]) - win_start_s) * 1000.0
    if not trials:
        return centers_ms, np.zeros(len(edges) - 1)

    rows = []
    for trial_idx in trials:
        times = _trial_spike_times_in_window(
            spike_times[trial_idx],
            t_bins[trial_idx],
            start_time,
            end_time,
        )
        counts, _ = np.histogram(times, bins=edges)
        rows.append(counts)

    rate = np.mean(rows, axis=0) / bin_s / n_cells
    return centers_ms, rate


def plot_population_psth_axis(
    ax,
    payload,
    start_time,
    end_time,
    xlim,
    xticks,
    bin_ms=PSTH_BIN_MS,
):
    set1_trials, set2_trials = _trials_by_cluster(payload)
    x1, psth1 = _cluster_psth(payload, set1_trials, start_time, end_time, bin_ms=bin_ms)
    x2, psth2 = _cluster_psth(payload, set2_trials, start_time, end_time, bin_ms=bin_ms)

    ax.plot(x1, psth1, color="blue", lw=PSTH_LINEWIDTH, alpha=0.9)
    ax.plot(x2, psth2, color="red", lw=PSTH_LINEWIDTH, alpha=0.9)
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Spikes/s", fontsize=AXIS_LABEL_FONT_SIZE)
    ax.tick_params(direction="in", length=3, width=0.8, labelsize=TICK_LABEL_FONT_SIZE)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return ax


def _plot_population_panel(fig, payload, rects, letter):
    ax_az = fig.add_axes(rects["az"])
    ax_el = fig.add_axes(rects["el"], sharex=ax_az)
    ax_psth = fig.add_axes(rects["psth"], sharex=ax_az) if SHOW_PSTH else None
    ax_raster = fig.add_axes(rects["raster"], sharex=ax_az)

    duration_ms = (payload["plot_end_time"] - payload["plot_start_time"]) * DT * 1000
    x_max = np.ceil(duration_ms / 100) * 100
    xlim = (0, x_max)
    xticks = np.arange(0, x_max + 1, 100)

    raster_trial_labels, show_raster_trial_ids, raster_ylabel = _raster_trial_labels(payload)

    plot_population_eye_trace_axes(
        ax_az,
        ax_el,
        payload["eyepos"],
        payload["iix"],
        payload["clusters"],
        payload["plot_start_time"],
        payload["plot_end_time"],
        bins_x_axis=USE_BINS_X_AXIS,
        dt=DT,
        xlim=xlim,
        xticks=xticks,
        ylim=(-0.58, 0.58),
        show_xticklabels=False,
        linewidth=EYE_TRACE_LINEWIDTH,
        alpha=0.85,
        labelsize=AXIS_LABEL_FONT_SIZE,
        tick_labelsize=TICK_LABEL_FONT_SIZE,
    )
    if ax_psth is not None:
        plot_population_psth_axis(
            ax_psth,
            payload,
            payload["plot_start_time"],
            payload["plot_end_time"],
            xlim=xlim,
            xticks=xticks,
        )
    raster_gap = 10
    raster_info = plot_population_raster_axis(
        ax_raster,
        payload["robs"],
        payload["iix"],
        payload["clusters"],
        payload["plot_start_time"],
        payload["plot_end_time"],
        gap=raster_gap,
        bins_x_axis=USE_BINS_X_AXIS,
        dt=DT,
        render="line",
        line_height=RASTER_LINE_HEIGHT,
        line_linewidth=RASTER_LINE_WIDTH,
        use_spike_times=True,
        spike_times_trials=payload["spike_times_trials"],
        trial_t_bins=payload["trial_t_bins"],
        trial_ids=raster_trial_labels,
        show_trial_ids=show_raster_trial_ids,
        group_divider_color=RASTER_GROUP_DIVIDER_COLOR,
        show_trial_dividers=True,
        trial_divider_color=RASTER_TRIAL_DIVIDER_COLOR,
        trial_divider_linewidth=RASTER_TRIAL_DIVIDER_LINEWIDTH,
        xlim=xlim,
        xticks=xticks,
        ylabel=raster_ylabel,
        labelsize=AXIS_LABEL_FONT_SIZE,
        tick_labelsize=RASTER_TICK_LABEL_FONT_SIZE,
    )
    _style_panel_axes(ax_az, ax_el, ax_raster, ax_psth=ax_psth)

    axes = {
        "az": ax_az,
        "el": ax_el,
        "psth": ax_psth,
        "raster": ax_raster,
        "raster_info": raster_info,
    }
    _draw_panel_gray_window(fig, axes, payload.get("gray_window_end_ms"))
    _draw_raster_group_divider(fig, ax_raster, payload, raster_gap)

    title_x, title_y = rects["title"]
    letter_x, letter_y = rects["letter"]
    fig.text(
        title_x,
        title_y,
        payload["title"],
        ha="left",
        va="bottom",
        fontsize=SESSION_TITLE_FONT_SIZE,
        fontweight="bold",
    )
    fig.text(
        letter_x,
        letter_y,
        letter,
        ha="left",
        va="bottom",
        fontsize=PANEL_LETTER_FONT_SIZE,
        fontweight="bold",
    )

    return axes


def population_cohorts():
    import yaml

    return yaml.safe_load(Path(__file__).with_name("cohorts.yaml").read_text())


def plot_extended_population_examples(fig=None, examples=EXAMPLES):
    if len(examples) != 4:
        raise ValueError("This extended figure expects exactly four examples for a 2x2 layout")

    if fig is None:
        fig = plt.figure(figsize=FIGSIZE, dpi=300)
    else:
        fig.clear()

    cids_by_date = population_cohorts()
    axes_by_panel = []
    for rects, example, letter in zip(_extended_panel_rects(), examples, "ABCD"):
        date = example["date"]
        data = load_session(example["subject"], date, population_cids=cids_by_date[date])
        payload = population_payload(data, example)
        print(
            f"{payload['title']}: {len(data['cids'])} units, "
            f"trial IDs {data['trial_ids'][payload['iix']].tolist()}"
        )
        axes_by_panel.append(_plot_population_panel(fig, payload, rects, letter))
    return fig, axes_by_panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New scratch directory")
    parser.add_argument("--font-dir", type=Path, help="Directory holding Arial.ttf and Arial_Bold.ttf")
    args = parser.parse_args()
    if args.font_dir is not None:
        for filename in ("Arial.ttf", "Arial_Bold.ttf"):
            font_manager.fontManager.addfont(args.font_dir / filename)
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    for suffix in ("CACHE", "FIGURES", "STATS"):
        os.environ[f"VISIONCORE_{suffix}_DIR"] = str(out / suffix.lower())
    style = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "pdf.compression": 0,
        "image.interpolation": "none",
        "image.resample": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    }
    with mpl.rc_context(rc=style):
        fig, _ = plot_extended_population_examples()
        for suffix, dpi in (("svg", 400), ("pdf", 400), ("png", 300)):
            fig.savefig(args.output_dir / f"{OUTPUT_STEM}.{suffix}", dpi=dpi)
        plt.close(fig)


if __name__ == "__main__":
    main()
