"""ED2's manual groups and axes from the author's figure_align_population_util.py."""

import matplotlib.pyplot as plt
import numpy as np


def _trial_label(trial_ids, trial_idx, fallback, show_trial_ids=False):
    if not show_trial_ids or trial_ids is None:
        return fallback
    return int(np.asarray(trial_ids)[trial_idx])


def plot_spikes_as_lines(
    ax, spike_x, spike_y, spike_vals=None, height=1.0, color="k", linewidth=0.5, alpha=1.0
):
    """
    Plot spikes as vertical line segments with optional alpha variation based on spike values.

    Parameters:
    - ax: matplotlib axis
    - spike_x: array of x (time) positions
    - spike_y: array of y (row) positions
    - spike_vals: optional array of spike values for alpha variation
    - height: height of each line segment
    - color: line color
    - linewidth: line width
    - alpha: base alpha (modulated by spike_vals if provided)
    """
    spike_x = np.asarray(spike_x)
    spike_y = np.asarray(spike_y)

    if spike_x.size == 0:
        return None

    if spike_vals is None:
        # Simple case: all spikes same alpha
        x_lines = np.vstack([spike_x, spike_x, np.full(len(spike_x), np.nan)])
        y_lines = np.vstack([spike_y, spike_y + height, np.full(len(spike_y), np.nan)])
        y_lines = np.vstack([spike_y, spike_y + height, np.full(len(spike_y), np.nan)])
        return ax.plot(
            x_lines.ravel(order="F"),
            y_lines.ravel(order="F"),
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            rasterized=True,
        )[0]

    # Alpha varies by spike value
    spike_vals = np.asarray(spike_vals)
    unique_vals = np.unique(spike_vals)
    # print(np.unique_counts(spike_vals))
    vmin, vmax = unique_vals[0], unique_vals[-1]
    handles = []

    for val in unique_vals:
        sel = spike_vals == val
        if not np.any(sel):
            continue
        if vmax > vmin:
            norm = (val - vmin) / (vmax - vmin)
            alpha_val = np.clip(0.5 + 0.9 * norm, 0.0, 1.0) * alpha
            # print(alpha_val)
        else:
            alpha_val = alpha

        x_sel, y_sel = spike_x[sel], spike_y[sel]
        x_lines = np.vstack([x_sel, x_sel, np.full(sel.sum(), np.nan)])
        y_lines = np.vstack([y_sel, y_sel + height, np.full(sel.sum(), np.nan)])
        handles.append(
            ax.plot(
                x_lines.ravel(order="F"),
                y_lines.ravel(order="F"),
                color=color,
                linewidth=linewidth,
                alpha=alpha_val,
                rasterized=True,
            )[0]
        )
    return handles


def _get_trial_spikes(trial_idx, robs, use_spike_times, spike_times_trials, trial_t_bins, dt, num_cells):
    """
    Extract spike times and cells for a single trial.

    Returns:
        times: array of time positions (bin indices for robs, fractional for spike_times)
        cells: array of cell indices
        vals: array of spike values (for alpha) or None if using spike_times
    """
    if use_spike_times and spike_times_trials is not None:
        # Get time bounds from trial_t_bins (handle sparse NaN-padded arrays)
        t_bins = trial_t_bins[trial_idx]
        valid_mask = ~np.isnan(t_bins)
        if not np.any(valid_mask):
            # No valid time bins for this trial
            return np.array([]), np.array([]), None

        valid_t_bins = t_bins[valid_mask]
        valid_indices = np.where(valid_mask)[0]
        first_valid_idx = valid_indices[0]  # Index offset for bin coordinates

        t_start = valid_t_bins[0] - dt / 2  # left edge of first valid bin
        t_end = valid_t_bins[-1] + dt / 2  # right edge of last valid bin

        times_list = []
        cells_list = []
        for cell_idx in range(num_cells):
            cell_spikes = np.atleast_1d(np.asarray(spike_times_trials[trial_idx][cell_idx]))
            if cell_spikes.size == 0:
                continue
            # Filter to time window
            mask = (cell_spikes >= t_start) & (cell_spikes < t_end)
            filtered = cell_spikes[mask]
            if filtered.size > 0:
                # Convert to fractional bin coordinates
                # Offset by first_valid_idx so coordinates align with slice position, not first valid bin
                bin_coords = (filtered - t_start) / dt + first_valid_idx
                times_list.append(bin_coords)
                cells_list.append(np.full(filtered.size, cell_idx))

        if times_list:
            times = np.concatenate(times_list)
            cells = np.concatenate(cells_list).astype(int)
        else:
            times = np.array([])
            cells = np.array([])

        vals = None  # No alpha variation for spike times

        # Verification: compare with robs
        # Only count robs bins that correspond to valid (non-NaN) time bins
        # When window is expanded beyond fixation, only compare the valid region
        n_valid_bins = len(valid_t_bins)
        # Sum robs only at valid bin positions
        robs_sum = int(np.nansum(robs[trial_idx, valid_indices, :]))

        if robs_sum != len(times):
            # Debug: check the time ranges
            all_spikes = []
            for cell_idx in range(num_cells):
                cell_spikes = np.atleast_1d(np.asarray(spike_times_trials[trial_idx][cell_idx]))
                if cell_spikes.size > 0:
                    all_spikes.extend(cell_spikes)
            all_spikes = np.array(all_spikes)

            print(f"MISMATCH trial {trial_idx}:")
            print(f"  valid t_bins range: [{valid_t_bins[0]:.6f}, {valid_t_bins[-1]:.6f}]")
            print(f"  filter window: [{t_start:.6f}, {t_end:.6f})")
            print(f"  valid_indices: {first_valid_idx} to {valid_indices[-1]} ({n_valid_bins} bins)")
            print(f"  spike_times_trials has {len(all_spikes)} total spikes for this trial")
            if len(all_spikes) > 0:
                print(f"  spike times range: [{all_spikes.min():.6f}, {all_spikes.max():.6f}]")
                in_window = ((all_spikes >= t_start) & (all_spikes < t_end)).sum()
                print(f"  spikes in filter window: {in_window}")
            print(f"  robs_sum={robs_sum}, spike_times_in_window={len(times)}")

        return times, cells, vals
    else:
        # Use binned robs data
        spikes = robs[trial_idx, :]  # [time, cells]
        times, cells = np.where(spikes > 0)
        vals = spikes[times, cells]
        return times, cells, vals


def _population_cluster_colors(cluster_colors=None):
    colors = {0: "blue", 1: "red", -1: "0.45"}
    if cluster_colors is not None:
        colors.update(cluster_colors)
    return colors


def _population_time_axis(start_time, end_time, bins_x_axis=False, dt=1 / 240, relative=True):
    t_bins = np.arange(int(start_time), int(end_time))
    if relative:
        t_bins = t_bins - int(start_time)
    if bins_x_axis:
        return t_bins
    return t_bins * dt * 1000


def _population_x_limits(start_time, end_time, bins_x_axis=False, dt=1 / 240, xlim=None, relative=True):
    if xlim is not None:
        return xlim
    duration = int(end_time) - int(start_time)
    if bins_x_axis:
        return (0, duration) if relative else (int(start_time), int(end_time))
    duration_ms = duration * dt * 1000
    if not relative:
        return int(start_time) * dt * 1000, int(end_time) * dt * 1000
    tick_base = 100 if duration_ms > 250 else 50
    return 0, np.ceil(duration_ms / tick_base) * tick_base


def _population_x_ticks(xlim, bins_x_axis=False):
    xmin, xmax = xlim
    if bins_x_axis:
        step = 20 if xmax <= 100 else 50
    else:
        step = 100 if xmax > 250 else 50
    return np.arange(xmin, xmax + step * 0.5, step)


def _slice_trial_t_bins_for_window(trial_t_bins, start_time, end_time, n_trials):
    if trial_t_bins is None:
        return None
    t_bins = trial_t_bins
    if isinstance(t_bins, list) and len(t_bins) == 1 and isinstance(t_bins[0], list):
        t_bins = t_bins[0]
    if len(t_bins) != n_trials:
        raise ValueError(f"trial_t_bins must contain one entry per trial ({n_trials}); got {len(t_bins)}")
    first = np.asarray(t_bins[0])
    if first.ndim > 0 and len(first) >= int(end_time):
        return [np.asarray(tb)[int(start_time) : int(end_time)] for tb in t_bins]
    return t_bins


def plot_population_eye_trace_axes(
    ax_az,
    ax_el,
    eyepos,
    iix,
    clusters,
    start_time,
    end_time,
    bins_x_axis=False,
    dt=1 / 240,
    relative_x_axis=True,
    show_unclustered_points=False,
    plot_all_traces=False,
    cluster_colors=None,
    linewidth=0.75,
    alpha=0.85,
    background_alpha=0.12,
    background_linewidth=0.45,
    ylim=(-0.6, 0.6),
    xlim=None,
    xticks=None,
    show_xticklabels=False,
    az_ylabel="Az. (°)",
    el_ylabel="El. (°)",
    labelsize=8,
    tick_labelsize=7,
):
    """Draw population azimuth/elevation traces into existing axes."""
    colors = _population_cluster_colors(cluster_colors)
    iix = np.asarray(iix, dtype=int)
    clusters = np.asarray(clusters, dtype=int)
    t_vals = _population_time_axis(
        start_time, end_time, bins_x_axis=bins_x_axis, dt=dt, relative=relative_x_axis
    )
    xlim = _population_x_limits(start_time, end_time, bins_x_axis, dt, xlim, relative_x_axis)
    xticks = _population_x_ticks(xlim, bins_x_axis) if xticks is None else xticks

    if plot_all_traces:
        selected = set(iix.tolist())
        for trial_idx in range(eyepos.shape[0]):
            if trial_idx in selected:
                continue
            trace = eyepos[trial_idx, int(start_time) : int(end_time), :]
            valid = ~np.isnan(trace).any(axis=-1)
            if valid.any():
                ax_az.plot(
                    t_vals[valid],
                    trace[valid, 0],
                    color="0.65",
                    alpha=background_alpha,
                    linewidth=background_linewidth,
                    zorder=1,
                )
                ax_el.plot(
                    t_vals[valid],
                    trace[valid, 1],
                    color="0.65",
                    alpha=background_alpha,
                    linewidth=background_linewidth,
                    zorder=1,
                )

    for trial_idx, cluster_id in zip(iix, clusters):
        if cluster_id < 0 and not show_unclustered_points:
            continue
        trace = eyepos[trial_idx, int(start_time) : int(end_time), :]
        color = colors.get(int(cluster_id), colors[-1])
        ax_az.plot(t_vals, trace[:, 0], color=color, alpha=alpha, linewidth=linewidth, zorder=3)
        ax_el.plot(t_vals, trace[:, 1], color=color, alpha=alpha, linewidth=linewidth, zorder=3)

    for ax in (ax_az, ax_el):
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.tick_params(axis="both", labelsize=tick_labelsize, length=3, width=0.8, direction="in")
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        if ylim is not None:
            ax.set_ylim(*ylim)

    ax_az.set_ylabel(az_ylabel, fontsize=labelsize)
    ax_el.set_ylabel(el_ylabel, fontsize=labelsize)
    if not show_xticklabels:
        plt.setp(ax_az.get_xticklabels(), visible=False)
        plt.setp(ax_el.get_xticklabels(), visible=False)
    else:
        plt.setp(ax_az.get_xticklabels(), visible=False)
    return ax_az, ax_el


def plot_population_raster_axis(
    ax,
    robs,
    iix,
    clusters,
    start_time,
    end_time,
    gap=16,
    bins_x_axis=False,
    dt=1 / 240,
    relative_x_axis=True,
    render="line",
    line_height=0.7,
    line_linewidth=0.35,
    line_alpha=1.0,
    use_spike_times=False,
    spike_times_trials=None,
    trial_t_bins=None,
    trial_ids=None,
    show_trial_ids=True,
    show_group_divider=True,
    group_divider_color="0.65",
    show_trial_dividers=False,
    trial_divider_color="0.65",
    trial_divider_linewidth=0.4,
    cluster_colors=None,
    xlim=None,
    xticks=None,
    xlabel=None,
    ylabel="Trial",
    labelsize=8,
    tick_labelsize=7,
):
    """Draw a clustered population raster into an existing axis."""
    colors = _population_cluster_colors(cluster_colors)
    iix = np.asarray(iix, dtype=int)
    clusters = np.asarray(clusters, dtype=int)

    start_time = int(start_time)
    end_time = int(end_time)
    robs_window = robs[:, start_time:end_time, :]
    n_trials = robs.shape[0]
    num_cells = robs_window.shape[2]
    t_bins_window = _slice_trial_t_bins_for_window(trial_t_bins, start_time, end_time, n_trials)

    spike_x = []
    spike_y = []
    spike_vals = []
    trial_info = []
    row_number = 1
    row_start = 0
    n_cluster0 = int(np.sum(clusters == 0))

    for cluster_id in (0, 1):
        for local_idx, trial_idx in enumerate(iix):
            if int(clusters[local_idx]) != cluster_id:
                continue

            times, cells, vals = _get_trial_spikes(
                int(trial_idx),
                robs_window,
                use_spike_times,
                spike_times_trials,
                t_bins_window,
                dt,
                num_cells,
            )
            offset = 0 if relative_x_axis else start_time
            if bins_x_axis:
                times_plot = times + offset
            else:
                times_plot = (times + offset) * dt * 1000
            spike_x.extend(times_plot)
            spike_y.extend(row_start + cells)
            if vals is not None:
                spike_vals.extend(vals)

            label = _trial_label(trial_ids, int(trial_idx), row_number, show_trial_ids)
            trial_info.append((row_start + num_cells / 2, label, cluster_id))
            row_start += num_cells + gap
            row_number += 1

    total_rows = max(row_start - gap, 1)
    if spike_x:
        if render == "line":
            plot_spikes_as_lines(
                ax,
                np.asarray(spike_x),
                np.asarray(spike_y),
                np.asarray(spike_vals) if spike_vals else None,
                height=line_height,
                color="k",
                linewidth=line_linewidth,
                alpha=line_alpha,
            )
        elif render == "scatter":
            ax.scatter(spike_x, spike_y, s=0.45, c="black", marker="|", linewidths=0.6, rasterized=True)
        else:
            raise ValueError(f"Unsupported render mode for axis raster: {render}")

    if show_trial_dividers:
        block_h = num_cells + gap
        for boundary_idx in range(1, len(trial_info)):
            if show_group_divider and boundary_idx == n_cluster0:
                continue
            ax.axhline(
                boundary_idx * block_h - gap / 2,
                color=trial_divider_color,
                linewidth=trial_divider_linewidth,
                linestyle="--",
                zorder=1,
            )

    if show_group_divider and n_cluster0 > 0 and n_cluster0 < len(trial_info):
        divider_y = n_cluster0 * (num_cells + gap) - gap / 2
        ax.axhline(divider_y, color=group_divider_color, linewidth=0.6, zorder=2)

    xlim = _population_x_limits(start_time, end_time, bins_x_axis, dt, xlim, relative_x_axis)
    xticks = _population_x_ticks(xlim, bins_x_axis) if xticks is None else xticks
    ax.set_xlim(*xlim)
    ax.set_xticks(xticks)
    ax.set_ylim(total_rows, 0)

    tick_positions = [info[0] for info in trial_info]
    tick_labels = [str(info[1]) for info in trial_info]
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels)
    for tick_label, info in zip(ax.get_yticklabels(), trial_info):
        tick_label.set_color(colors.get(int(info[2]), colors[-1]))

    if xlabel is None:
        xlabel = "Time from fixation onset (bins)" if bins_x_axis else "Time from fixation onset (ms)"
    ax.set_xlabel(xlabel, fontsize=labelsize)
    ax.set_ylabel(ylabel, fontsize=labelsize)
    ax.tick_params(axis="x", labelsize=tick_labelsize, length=3, width=0.8, direction="in")
    ax.tick_params(axis="y", labelsize=tick_labelsize, length=0, width=0.8, pad=3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)

    return {
        "spike_x": np.asarray(spike_x),
        "spike_y": np.asarray(spike_y),
        "trial_info": trial_info,
        "total_rows": total_rows,
    }


def get_manual_trial_clusters(trial_ids, trials_to_show_set1, trials_to_show_set2, strict=True):
    """Build cluster assignments from explicit dataset trial IDs.

    Set 1 is assigned to cluster 0 (blue/top); set 2 is assigned to
    cluster 1 (red/bottom). The returned iix order preserves the user-provided
    trial order within each set.
    """
    trial_ids = np.asarray(trial_ids, dtype=int)
    id_to_index = {int(trial_id): idx for idx, trial_id in enumerate(trial_ids)}
    set1 = [int(trial_id) for trial_id in trials_to_show_set1]
    set2 = [int(trial_id) for trial_id in trials_to_show_set2]

    overlap = sorted(set(set1).intersection(set2))
    if overlap:
        raise ValueError(f"Manual trial IDs appear in both sets: {overlap}")

    requested = set1 + set2
    missing = [trial_id for trial_id in requested if trial_id not in id_to_index]
    if missing and strict:
        raise ValueError(f"Manual trial IDs not found after cleanup: {missing}")

    iix = []
    clusters = []
    for trial_id in set1:
        if trial_id in id_to_index:
            iix.append(id_to_index[trial_id])
            clusters.append(0)
    for trial_id in set2:
        if trial_id in id_to_index:
            iix.append(id_to_index[trial_id])
            clusters.append(1)

    return np.asarray(iix, dtype=int), np.asarray(clusters, dtype=int)
