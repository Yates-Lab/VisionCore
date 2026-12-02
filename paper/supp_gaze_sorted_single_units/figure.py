"""Regenerate ED1 from processed fixRSVP, gratings and gaborium banks.

Adapted from the author's generate_fig1d_tejas.py; see README for provenance.
"""

import argparse
import os
import warnings
from itertools import groupby
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from paper.supp_gaze_sorted_populations.rsvp import DT, load_session

EXAMPLE_CELLS = [
    ("Allen", "2022-03-04", 149),
    ("Allen", "2022-03-04", 92),
    ("Allen", "2022-03-04", 115),
    ("Allen", "2022-04-15", 154),
    ("Allen", "2022-04-06", 179),
]
ONSET_LEN_BINS = 5  # ~20 ms initial response delay
PULSE_LEN_BINS = 12  # 50 ms at 240 Hz (20 Hz pulse rate)
N_PULSES = 8  # 8 pulses × 50 ms = 400 ms
TOTAL_WINDOW_BINS = (0, ONSET_LEN_BINS + N_PULSES * PULSE_LEN_BINS)
DISTANCE_FROM_LINE_THRESHOLD = 0.3
MICROSACCADE_THRESHOLD = 0.3
OUTPUT_STEM = "fig1d_extended_single_cell_examples"

EXTENDED_FIGSIZE = (7.4, 10.2)
EXTENDED_TITLE_FONT_SIZE = 9.4
EXTENDED_PANEL_LETTER_FONT_SIZE = 15.5
RASTER_AXIS_LABEL_SIZE = 8.3
RASTER_TICK_LABEL_SIZE = 7.0
TOP_AXIS_TICK_LABEL_SIZE = 6.6
PROJECTION_LABEL_SIZE = 8.0
PROJECTION_TICK_LABEL_SIZE = 6.9


def compute_cell_payload(data, cell, orientation, peak_lag, sta):
    cell_col = list(data["cids"]).index(cell)
    eyepos = data["eyepos"]
    robs_cell = data["robs"][:, :, cell_col]
    segments = _compute_segments(eyepos, orientation, peak_lag)
    # Select the pulse with greatest mean count; never select the onset segment.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        example_idx = int(
            np.nanargmax([-np.inf, *[np.nanmean(robs_cell[:, s["start"] : s["end"]]) for s in segments[1:]]])
        )
    return {
        "cell": cell,
        "max_orientation": orientation,
        "peak_lag": peak_lag,
        "sta": sta,
        "total_window": TOTAL_WINDOW_BINS,
        "segments": segments,
        "example_segment_idx": example_idx,
        "eyepos_all": eyepos,
        "spike_times_all": [row[cell_col] for row in data["spike_times_trials"]],
        "trial_t_bins_all": data["trial_t_bins"],
    }


def _gratings_orientation(dset):
    from DataYatesV1.utils.data.filtering import get_valid_dfs
    from eval.gratings_analysis import gratings_analysis

    n_lags = 20
    dfs = get_valid_dfs(dset, n_lags).numpy().squeeze()
    phases = dset["stim_phase"].numpy()
    if phases.ndim == 3:
        phases = phases[:, phases.shape[1] // 2, phases.shape[2] // 2]
    result = gratings_analysis(
        robs=dset["robs"].numpy(),
        sf=dset["sf"].numpy().squeeze(),
        ori=dset["ori"].numpy().squeeze(),
        phases=phases,
        dt=DT,
        n_lags=n_lags,
        dfs=dfs,
        min_spikes=30,
    )
    return _orientations_by_cid(dset.metadata, result["peak_ori"])


def _orientations_by_cid(metadata, peaks):
    # The author's legacy gratings bank omitted CIDs; its columns were CID-indexed.
    return dict(zip(metadata.get("cids", range(len(peaks))), peaks, strict=True))


def _center_sta(img, ppd):
    h, w = img.shape

    centered = img - np.median(img)
    weights = np.abs(centered)
    rows_grid, cols_grid = np.indices(img.shape)
    if weights.sum() > 0:
        cr = (rows_grid * weights).sum() / weights.sum()
        cc = (cols_grid * weights).sum() / weights.sum()
    else:
        cr = (h - 1) / 2.0
        cc = (w - 1) / 2.0

    az_min = (-0.5 - cc) / ppd
    az_max = (w - 0.5 - cc) / ppd
    el_top = (cr + 0.5) / ppd
    el_bot = (cr - h + 0.5) / ppd
    extent = (az_min, az_max, el_bot, el_top)
    return {"image": centered, "extent": extent}


def _microsaccade_present(trial_eyepos, threshold=MICROSACCADE_THRESHOLD):
    med = np.nanmedian(trial_eyepos, axis=0)
    d = np.hypot(trial_eyepos[:, 0] - med[0], trial_eyepos[:, 1] - med[1])
    return np.any(d > threshold)


def _project_onto_orthogonal_line(
    eyepos, sort_window, max_orientation, peak_lag, distance_threshold=DISTANCE_FROM_LINE_THRESHOLD
):
    s, e = sort_window
    win_len = e - s
    s_shift = max(s - peak_lag, 0)
    e_shift = s_shift + win_len

    win = eyepos[:, s_shift:e_shift, :]
    cx = np.nanmedian(win[..., 0])
    cy = np.nanmedian(win[..., 1])

    ortho = max_orientation + 90.0
    slope = np.tan(np.deg2rad(ortho))
    intercept = cy - slope * cx
    norm = np.sqrt(1 + slope**2)

    valid, projections = [], []
    for i in range(eyepos.shape[0]):
        trace = eyepos[i, s_shift:e_shift, :]
        if np.isnan(trace).all():
            continue
        if _microsaccade_present(trace):
            continue
        med = np.nanmedian(trace, axis=0)
        d = abs(slope * med[0] - med[1] + intercept) / norm
        if d >= distance_threshold:
            continue
        x_proj = (med[0] + slope * (med[1] - intercept)) / (1 + slope**2)
        valid.append(i)
        projections.append(x_proj)

    if not valid:
        return {
            "iix": np.array([], dtype=int),
            "distances": np.array([]),
            "signed_proj": np.array([]),
            "cx": float(cx),
            "cy": float(cy),
            "slope": float(slope),
        }
    proj_arr = np.array(projections)
    order = np.argsort(proj_arr)
    iix = np.array(valid)[order]
    proj_sorted = proj_arr[order]
    distances = (proj_sorted - proj_sorted[0]) * norm
    med_proj = np.median(proj_sorted)
    signed = (proj_sorted - med_proj) * norm
    return {
        "iix": iix,
        "distances": distances,
        "signed_proj": signed,
        "cx": float(cx),
        "cy": float(cy),
        "slope": float(slope),
    }


def _segment_bounds(total_window=TOTAL_WINDOW_BINS):
    s0, e0 = total_window
    bounds = [(s0, min(s0 + ONSET_LEN_BINS, e0))]
    cur = bounds[0][1]
    for _ in range(N_PULSES):
        if cur >= e0:
            break
        nxt = min(cur + PULSE_LEN_BINS, e0)
        bounds.append((cur, nxt))
        cur = nxt
    return bounds


def _compute_segments(eyepos, max_orientation, peak_lag, total_window=TOTAL_WINDOW_BINS):
    segments = []
    for start, end in _segment_bounds(total_window):
        res = _project_onto_orthogonal_line(
            eyepos,
            (start, end),
            max_orientation,
            peak_lag,
        )
        segments.append(
            {
                "start": int(start),
                "end": int(end),
                "iix": res["iix"],
                "distances": res["distances"],
                "signed_proj": res["signed_proj"],
                "cx": res["cx"],
                "cy": res["cy"],
                "slope": res["slope"],
            }
        )
    return segments


def _global_proj_vmax(payload):
    vals = []
    for seg in payload["segments"]:
        sp = seg.get("signed_proj", np.array([]))
        if len(sp):
            vals.append(np.max(np.abs(sp)))
    return float(max(vals)) if vals else 1.0


def _eyepos_window_geometry(payload, segment_idx=None):
    seg_i = payload["example_segment_idx"] if segment_idx is None else segment_idx
    seg = payload["segments"][seg_i]
    iix = seg["iix"]
    peak_lag = int(payload["peak_lag"])
    eye_all = payload["eyepos_all"]

    win_len = seg["end"] - seg["start"]
    s_shift = max(seg["start"] - peak_lag, 0)
    e_shift = s_shift + win_len
    eye = eye_all[iix]

    cx = float(seg["cx"])
    cy = float(seg["cy"])
    slope = float(seg["slope"])
    return seg, eye, s_shift, e_shift, cx, cy, slope


def _draw_projection_line(ax, slope, lw=1.0, color="0.3"):
    """Draw a line through (0, 0) along the projection direction, sized to fill
    the current axis limits."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    L = np.hypot(max(abs(x0), abs(x1)), max(abs(y0), abs(y1)))
    theta = np.arctan(slope)
    dx = L * np.cos(theta)
    dy = L * np.sin(theta)
    ax.plot([-dx, dx], [-dy, dy], color=color, lw=lw, zorder=2)


def _fmt_deg(v):
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-") else "0"


def _style_top_axis(ax, half, tick=0.5):
    ticks = [-tick, 0.0, tick]
    lbl = [_fmt_deg(-tick), "0", _fmt_deg(tick)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(lbl)
    ax.set_yticks(ticks)
    ax.set_yticklabels(lbl)
    ax.tick_params(
        direction="in", length=3, width=0.8, labelsize=TOP_AXIS_TICK_LABEL_SIZE, top=True, right=True
    )
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.8)


def plot_sta_axis(ax, payload):
    sta = payload["sta"]
    img = sta["image"]
    vmax = float(np.nanmax(np.abs(img))) or 1.0
    ax.imshow(
        img,
        extent=sta["extent"],
        origin="upper",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_aspect("equal")
    return ax


def plot_eyepos_axis(ax, payload, segment_idx=None, proj_vmax=None):
    """Gaze traces in the example segment, centered at 0 (median),
    colored by signed projection on a shared coolwarm scale."""
    seg, eye, s_shift, e_shift, cx, cy, _slope = _eyepos_window_geometry(
        payload,
        segment_idx=segment_idx,
    )
    if proj_vmax is None:
        proj_vmax = _global_proj_vmax(payload)
    cmap = plt.cm.coolwarm
    norm = mpl.colors.Normalize(vmin=-proj_vmax, vmax=proj_vmax)

    sp = seg["signed_proj"]
    for idx in range(len(seg["iix"])):
        trace = eye[idx, s_shift:e_shift, :].copy()
        trace[:, 0] -= cx
        trace[:, 1] -= cy
        med = np.nanmedian(trace, axis=0)
        c = cmap(norm(sp[idx]))
        ax.plot(trace[:, 0], trace[:, 1], color=c, lw=0.5, alpha=0.65)
        ax.scatter(med[0], med[1], s=12, color=c, edgecolor="k", linewidth=0.3, zorder=3)
    ax.set_aspect("equal")
    return ax


def _set_shared_top_limits(ax_sta, ax_eye, payload, segment_idx=None, pad=0.05):
    sta_half = max(map(abs, payload["sta"]["extent"]))

    _seg, eye, s_shift, e_shift, cx, cy, _slope = _eyepos_window_geometry(
        payload,
        segment_idx=segment_idx,
    )
    eye_win = eye[:, s_shift:e_shift, :]
    eye_half = float(
        np.nanmax(
            [
                np.nanmax(np.abs(eye_win[..., 0] - cx)) if eye_win.size else 0.0,
                np.nanmax(np.abs(eye_win[..., 1] - cy)) if eye_win.size else 0.0,
            ]
        )
    )

    half = max(sta_half, eye_half) + pad
    half = min(half, 0.6)  # crop both top axes to central ±0.6 deg
    ax_sta.set_xlim(-half, half)
    ax_sta.set_ylim(-half, half)
    ax_eye.set_xlim(-half, half)
    ax_eye.set_ylim(-half, half)
    return half


def _segment_raster_lines(
    spike_times_list,
    trial_t_bins_list,
    trial_indices,
    seg_start_bin,
    seg_end_bin,
    y_positions,
    dt=DT,
    height=0.7,
):
    seg_start_s = seg_start_bin * dt
    seg_end_s = seg_end_bin * dt
    xs, ys = [], []
    for k, trial_i in enumerate(trial_indices):
        spikes = np.atleast_1d(np.asarray(spike_times_list[trial_i]))
        if spikes.size == 0:
            continue
        t_bins = np.asarray(trial_t_bins_list[trial_i])
        t_bins = t_bins[~np.isnan(t_bins)]
        if t_bins.size == 0:
            continue
        t0 = t_bins[0] - dt / 2
        rel = spikes - t0
        mask = (rel >= seg_start_s) & (rel < seg_end_s)
        if not np.any(mask):
            continue
        rel_ms = rel[mask] * 1000.0
        y0 = y_positions[k]
        for x in rel_ms:
            xs.extend([x, x, np.nan])
            ys.extend([y0, y0 + height, np.nan])
    return np.asarray(xs), np.asarray(ys)


def _add_projection_strip(ax_strip, source_ax, segment, n_rows, norm_proj, cmap):
    sp = segment["signed_proj"]
    n_last = len(sp)
    if n_last == 0:
        ax_strip.axis("off")
        return
    if n_last == 1:
        y_pos_last = np.array([0.5 * (n_rows - 1)])
    else:
        y_pos_last = np.linspace(0, n_rows - 1, n_last)

    row_h = n_rows / max(n_last, 1)
    ax_strip.set_xlim(0, 1)
    ax_strip.set_ylim(source_ax.get_ylim())
    for k in range(n_last):
        c = cmap(norm_proj(sp[k]))
        ax_strip.add_patch(
            Rectangle(
                (0, y_pos_last[k] - row_h / 2),
                1,
                row_h,
                facecolor=c,
                edgecolor="none",
                zorder=4,
            )
        )

    if np.any(sp < 0) and np.any(sp > 0):
        j = int(np.argmax(sp >= 0))
        if j == 0:
            y_zero = y_pos_last[0]
        else:
            sp_lo, sp_hi = sp[j - 1], sp[j]
            t = (0.0 - sp_lo) / (sp_hi - sp_lo)
            y_zero = y_pos_last[j - 1] + t * (y_pos_last[j] - y_pos_last[j - 1])
    else:
        y_zero = 0.5 * (y_pos_last[0] + y_pos_last[-1])

    ax_strip.set_xticks([])
    ax_strip.set_yticks([y_pos_last[0], y_zero, y_pos_last[-1]])
    ax_strip.set_yticklabels([f"{sp[0]:+.2f}", "0", f"{sp[-1]:+.2f}"])
    ax_strip.yaxis.tick_right()
    ax_strip.yaxis.set_label_position("right")
    ax_strip.set_ylabel("Gaze proj. (°)", fontsize=PROJECTION_LABEL_SIZE)
    ax_strip.yaxis.labelpad = -4
    ax_strip.tick_params(
        axis="y",
        labelsize=PROJECTION_TICK_LABEL_SIZE,
        direction="in",
        length=3,
        pad=1,
    )
    for spine in ax_strip.spines.values():
        spine.set_visible(False)


def plot_raster_axis(
    ax,
    payload,
    tick_height=0.7,
    tick_lw=0.6,
    show_segment_dividers=True,
    ordered=True,
    show_projection_strip=True,
    projection_ax=None,
    ylabel=None,
):
    segments = payload["segments"]
    spike_times = payload["spike_times_all"]
    t_bins = payload["trial_t_bins_all"]
    total_start_bin, total_end_bin = payload["total_window"]
    total_dur_ms = (total_end_bin - total_start_bin) * DT * 1000.0
    dt = DT

    n_rows = max((len(s["iix"]) for s in segments), default=0)
    if n_rows == 0:
        ax.set_title("no valid trials")
        return ax

    proj_vmax = _global_proj_vmax(payload)
    cmap = plt.cm.coolwarm
    norm_proj = mpl.colors.Normalize(vmin=-proj_vmax, vmax=proj_vmax)

    all_xs, all_ys = [], []
    for seg in segments:
        iix = seg["iix"] if ordered else np.sort(seg["iix"])
        n = len(iix)
        if n == 0:
            continue
        if n == 1:
            y_pos = np.array([0.5 * (n_rows - 1)])
        else:
            y_pos = np.linspace(0, n_rows - 1, n)
        xs, ys = _segment_raster_lines(
            spike_times,
            t_bins,
            iix,
            seg["start"],
            seg["end"],
            y_pos,
            dt=dt,
            height=tick_height,
        )
        if xs.size:
            all_xs.append(xs)
            all_ys.append(ys)

    if all_xs:
        ax.plot(
            np.concatenate(all_xs), np.concatenate(all_ys), color="k", lw=tick_lw, rasterized=True, zorder=3
        )

    if show_segment_dividers:
        for seg in segments[1:]:
            x_ms = seg["start"] * dt * 1000.0
            ax.axvline(x_ms, color="0.7", lw=0.4, ls="-", alpha=0.7, zorder=0)

    ax.set_ylim(n_rows, 0)
    ax.set_xlim(0, total_dur_ms)
    ax.set_xlabel("Time from fixation onset (ms)")

    # Left axis: 0 / N_trials with terse title.
    ax.set_yticks([0, n_rows])
    ax.set_yticklabels(["0", str(n_rows)])
    if ylabel is None:
        ylabel = "Trials, gaze ordered" if ordered else "Trials, unordered"
    ax.set_ylabel(ylabel, fontsize=RASTER_AXIS_LABEL_SIZE)
    ax.yaxis.labelpad = 3
    ax.tick_params(axis="y", labelsize=RASTER_TICK_LABEL_SIZE, direction="in", length=3, left=True, pad=1)

    # Single color strip to the right of the raster, for the last segment.
    last_seg = next((s for s in reversed(segments) if len(s["iix"])), None)
    if show_projection_strip and last_seg is not None:
        sp = last_seg["signed_proj"]
        n_last = len(sp)
        if n_last == 1:
            y_pos_last = np.array([0.5 * (n_rows - 1)])
        else:
            y_pos_last = np.linspace(0, n_rows - 1, n_last)

        if projection_ax is not None:
            _add_projection_strip(projection_ax, ax, last_seg, n_rows, norm_proj, cmap)
        else:
            gap_ms = 0.012 * total_dur_ms
            strip_w_ms = 0.025 * total_dur_ms
            x_left = total_dur_ms + gap_ms
            row_h = n_rows / max(n_last, 1)
            for k in range(n_last):
                c = cmap(norm_proj(sp[k]))
                ax.add_patch(
                    Rectangle(
                        (x_left, y_pos_last[k] - row_h / 2),
                        strip_w_ms,
                        row_h,
                        facecolor=c,
                        edgecolor="none",
                        zorder=4,
                        clip_on=False,
                    )
                )

            # Right axis: top / 0 / bottom labels for last-segment projection.
            ax_r = ax.twinx()
            ax_r.set_ylim(ax.get_ylim())
            if np.any(sp < 0) and np.any(sp > 0):
                j = int(np.argmax(sp >= 0))
                if j == 0:
                    y_zero = y_pos_last[0]
                else:
                    sp_lo, sp_hi = sp[j - 1], sp[j]
                    t = (0.0 - sp_lo) / (sp_hi - sp_lo)
                    y_zero = y_pos_last[j - 1] + t * (y_pos_last[j] - y_pos_last[j - 1])
            else:
                y_zero = 0.5 * (y_pos_last[0] + y_pos_last[-1])
            ax_r.set_yticks([y_pos_last[0], y_zero, y_pos_last[-1]])
            ax_r.set_yticklabels([f"{sp[0]:+.2f}", "0", f"{sp[-1]:+.2f}"])
            ax_r.set_ylabel("Gaze proj. (°)", fontsize=PROJECTION_LABEL_SIZE)
            ax_r.yaxis.labelpad = -4
            # Pad past the color strip so labels don't overlap it.
            ax_r.tick_params(axis="y", labelsize=PROJECTION_TICK_LABEL_SIZE, direction="in", length=3, pad=1)
            for s in ax_r.spines.values():
                s.set_visible(False)
    elif projection_ax is not None:
        projection_ax.axis("off")

    return ax


def _format_example_title(subject, date, cell):
    return f"{subject}_{date} unit {cell}"


def _style_compact_row_axes(row_axes):
    for key in ("raster_unordered", "raster_ordered"):
        ax = row_axes[key]
        ax.xaxis.label.set_size(RASTER_AXIS_LABEL_SIZE)
        ax.yaxis.label.set_size(RASTER_AXIS_LABEL_SIZE)
        ax.tick_params(axis="both", labelsize=RASTER_TICK_LABEL_SIZE, length=3, width=0.8)
        ax.yaxis.labelpad = 3
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)

    for key in ("sta", "eyepos"):
        ax = row_axes[key]
        ax.xaxis.label.set_size(TOP_AXIS_TICK_LABEL_SIZE)
        ax.yaxis.label.set_size(TOP_AXIS_TICK_LABEL_SIZE)
        ax.tick_params(axis="both", labelsize=TOP_AXIS_TICK_LABEL_SIZE, length=2.5, width=0.8)

    ax_projection = row_axes["projection"]
    ax_projection.yaxis.label.set_size(PROJECTION_LABEL_SIZE)
    ax_projection.yaxis.labelpad = -4
    ax_projection.tick_params(axis="y", labelsize=PROJECTION_TICK_LABEL_SIZE, length=3, width=0.8, pad=1)


def _plot_payload_row(fig, payload, rects, title=None, letter=None, show_raster_xlabels=True):
    ax_raster_unordered = fig.add_axes(rects["raster_unordered"])
    ax_raster_ordered = fig.add_axes(
        rects["raster_ordered"],
        sharex=ax_raster_unordered,
    )
    ax_projection = fig.add_axes(rects["projection"])
    ax_sta = fig.add_axes(rects["sta"])
    ax_eye = fig.add_axes(rects["eyepos"])

    plot_sta_axis(ax_sta, payload)
    plot_eyepos_axis(ax_eye, payload)
    half = _set_shared_top_limits(ax_sta, ax_eye, payload)

    # Projection line on both top axes (drawn after limits so it spans them).
    seg = payload["segments"][payload["example_segment_idx"]]
    slope = float(seg["slope"])
    _draw_projection_line(ax_sta, slope, lw=1.0, color="0.25")
    _draw_projection_line(ax_eye, slope, lw=2.0, color="0.25")

    _style_top_axis(ax_sta, half)
    _style_top_axis(ax_eye, half)
    ax_sta.tick_params(axis="x", labelbottom=False)
    for ax in (ax_sta, ax_eye):
        ax.yaxis.tick_right()
        ax.tick_params(axis="y", left=False, right=True, labelleft=False, labelright=True, pad=2)

    plot_raster_axis(
        ax_raster_unordered,
        payload,
        ordered=False,
        show_projection_strip=False,
        ylabel="Trials, unordered",
    )
    plot_raster_axis(
        ax_raster_ordered,
        payload,
        ordered=True,
        show_projection_strip=True,
        projection_ax=ax_projection,
        ylabel="Trials, gaze ordered",
    )

    ax_raster_unordered.spines["top"].set_visible(False)
    ax_raster_ordered.spines["top"].set_visible(False)

    row_axes = {
        "raster_unordered": ax_raster_unordered,
        "raster_ordered": ax_raster_ordered,
        "projection": ax_projection,
        "sta": ax_sta,
        "eyepos": ax_eye,
    }
    _style_compact_row_axes(row_axes)
    if not show_raster_xlabels:
        for ax in (ax_raster_unordered, ax_raster_ordered):
            ax.set_xlabel("")
            ax.tick_params(axis="x", labelbottom=False)

    if title is not None:
        x = rects["raster_unordered"][0]
        y = rects["raster_unordered"][1] + rects["raster_unordered"][3] + 0.006
        fig.text(x, y, title, ha="left", va="bottom", fontsize=EXTENDED_TITLE_FONT_SIZE, fontweight="bold")

    if letter is not None:
        x = rects["raster_unordered"][0] - 0.050
        y = rects["raster_unordered"][1] + rects["raster_unordered"][3] + 0.004
        fig.text(
            x, y, letter, ha="left", va="bottom", fontsize=EXTENDED_PANEL_LETTER_FONT_SIZE, fontweight="bold"
        )

    return row_axes


def _extended_row_rects(bottom, row_h):
    raster_y = bottom
    raster_h = row_h
    mini_x = 0.815
    mini_w = 0.140
    mini_h = row_h * 0.455
    mini_gap = row_h * 0.045
    mini_pad = (row_h - 2 * mini_h - mini_gap) / 2
    mini_y_shift = row_h * 0.035
    return {
        "raster_unordered": [0.075, raster_y, 0.295, raster_h],
        "raster_ordered": [0.435, raster_y, 0.295, raster_h],
        "projection": [0.740, raster_y, 0.013, raster_h],
        "sta": [mini_x, bottom + mini_pad + mini_h + mini_gap + mini_y_shift, mini_w, mini_h],
        "eyepos": [mini_x, bottom + mini_pad + mini_y_shift, mini_w, mini_h],
    }


def plot_extended_examples(payloads, fig=None, examples=EXAMPLE_CELLS, row_letters=None):
    if row_letters is None:
        row_letters = [chr(ord("A") + i) for i in range(len(examples))]

    if fig is None:
        fig = plt.figure(figsize=EXTENDED_FIGSIZE, dpi=300)
    else:
        fig.clear()

    top = 0.965
    bottom_margin = 0.035
    row_gap = 0.072
    row_h = (top - bottom_margin - row_gap * (len(examples) - 1)) / len(examples)

    axes_by_example = []
    for i, ((subject, date, cell), letter) in enumerate(zip(examples, row_letters)):
        bottom = top - (i + 1) * row_h - i * row_gap
        payload = payloads[subject, date, cell]
        row_axes = _plot_payload_row(
            fig,
            payload,
            _extended_row_rects(bottom, row_h),
            title=_format_example_title(subject, date, cell),
            letter=letter,
            show_raster_xlabels=True,
        )
        axes_by_example.append(row_axes)

    return fig, axes_by_example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="New scratch directory")
    parser.add_argument("--device", default="cuda", help="Torch device for STA/STE (author: cuda)")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True)
    # Shared STA/STE always writes its freshly calculated intermediate; isolate it.
    for suffix in ("CACHE", "FIGURES", "STATS"):
        os.environ[f"VISIONCORE_{suffix}_DIR"] = str(out / suffix.lower())
    from DataYatesV1.utils.io import YatesV1Session
    from eval.sta_ste import compute_sta_ste, peak_lag_from_ste
    from manuscript.render_support import enlarge_pdf_text

    payloads = {}
    for (subject, date), examples in groupby(EXAMPLE_CELLS, key=lambda row: row[:2]):
        session_name = f"{subject}_{date}"
        data = load_session(subject, date)
        session = YatesV1Session(session_name)
        orientations = _gratings_orientation(session.get_dataset("gratings", strict=True))
        ppd = float(session.get_dataset("gaborium", strict=True).metadata["ppd"])
        cluster_rows = {cid: i for i, cid in enumerate(session.get_cluster_ids())}
        stats = compute_sta_ste(session_name, recalc=True, device=args.device)
        for example in examples:
            cell = example[2]
            row = cluster_rows[cell]
            lag = peak_lag_from_ste(stats["stes"][row])
            sta = _center_sta(np.asarray(stats["stas"][row, lag], dtype=float), ppd)
            payload = compute_cell_payload(data, cell, float(orientations[cell]), lag, sta)
            payloads[example] = payload
            print(
                f"{session_name} CID {cell}: orientation={orientations[cell]:.6f}° lag={lag} bins "
                f"pulse={payload['example_segment_idx']} segment_trials="
                f"{[len(s['iix']) for s in payload['segments']]}"
            )
    with mpl.rc_context(rc={"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, _ = plot_extended_examples(payloads)
        for suffix, dpi in (("svg", 400), ("pdf", 400), ("png", 300)):
            fig.savefig(out / f"{OUTPUT_STEM}.{suffix}", dpi=dpi)
        plt.close(fig)
        print(enlarge_pdf_text(out / f"{OUTPUT_STEM}.pdf", out / "supplement1.pdf", 7.0))


if __name__ == "__main__":
    main()
