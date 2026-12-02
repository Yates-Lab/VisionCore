# Extended Data Figure 2: gaze-sorted populations

The four panels preserve the authors' two ordered four-trial groups per session. The gaze traces and exact-time spike rasters show the first 400 ms of fixation, with the first 150 ms shaded. The population PSTH averages 5 ms spike counts across the trials in each group and divides by bin width and the number of units. Missing requested trial IDs stop the run.

## Inputs

On `solo`, the registered DataYatesV1 root is `/mnt/ssd/YatesMarmoV1`. ED2 uses Allen sessions `2022-02-16`, `2022-02-24`, `2022-04-08`, and `2022-04-06`, in that order. For each session, the shared RSVP reconstruction needs:

- `processed/<session>/datasets/fixrsvp.dset`, the native 240 Hz bank, including recorded gaze, bin centers, trial and PSTH indices, and spike counts.
- `mat/<session>_struct.mat`, the experiment metadata for display flips, image IDs and clock conversion.
- `processed/<session>/ephys_metadata.json` and `ks4/sorter_output/{spike_times,spike_clusters}.npy`. DataYatesV1 also checks for `amplitudes.npy` and `spike_templates.npy` in the sorter output. Keep `ks4/spikeinterface_log.json`, `full_st.npy`, and `kept_spikes.npy` alongside their original outputs if present; the latter two are not used to extract times.
- `processed/<session>/qc/amp_truncation/truncation.npz` for the configured missing-spike filter. The ED1 session-discovery path through the shared loader also checks for `processed/<session>/dpi/ddpi.csv`.

Neither the raw voltage recording nor a collated-author pickle is needed. `rsvp.py` rebuilds the trial arrays from the registered banks and sidecars, verifies exact spike times against the binned counts before and after cleanup, and carries the original trial IDs through duplicate removal, minimum fixation duration (20 bins), and stimulus-sequence alignment (25-bin salvage threshold). Use the native dataset config `experiments/dataset_configs/multi_basic_240_rsvp.yaml`. `cohorts.yaml` supplies the four **ordered** author CID lists (120, 156, 139 and 182 units). The CID lists in the checkout's ordinary session configs differ and are not substitutes.

## Run on `solo`

Run from the repository root with the existing VisionCore workspace environment and DataYatesV1 session registry. The author's font was Arial; use installed Arial or pass the directory containing `Arial.ttf` and `Arial_Bold.ttf`. Without those fonts, Matplotlib may substitute a different face.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/v1-fovea/.venv" PYTHONDONTWRITEBYTECODE=1
umask 077
scratch=$(mktemp -d "$HOME/v1-fovea/ed2-fresh.XXXXXXXX")
export MPLCONFIGDIR="$scratch/mpl" MPLBACKEND=Agg
SOURCE_DATE_EPOCH=1780928967 uv run --no-sync --offline python -m \
    paper.supp_gaze_sorted_populations.figure --output-dir "$scratch/ed2" \
    --font-dir /path/to/Arial-directory
uv run --no-sync --offline --with pytest python -m pytest -p no:cacheprovider -q \
    paper/supp_gaze_sorted_populations/test_ed2.py
```

The output directory must be new. The command writes PDF, SVG and PNG there and does not copy or overwrite anything in `manuscript/`. The recorded reference creation time is optional; it only affects PDF metadata. Verification used Python 3.12, NumPy 1.26.4, Matplotlib 3.10.8, PyTorch 2.10.0+cu128 and DataYatesV1 `9d69d05a9085442f09a06e44738ebe0861dd1e81`.

## Provenance

`figure.py` is adapted from the author's `ryan/fig1/generate_fig1_population_extended_tejas.py` on `yoru` (SHA-256 `88e0f1114d522c54b5a74bfb62dcc7af4b82f14974b5a80175bc23a47d01c2dc`). `population_axes.py` retains the relevant helpers from `tejas/rsvp_aligned/figure_align_population_util.py` (SHA-256 `ab419ef1f278b512d756a72b43e6fa5d2b5845574a8e8db028bf0a4ab5ad1878`). The four CID lists come from that tree's `experiments/dataset_configs/sessions/Allen_*.yaml`; the submitted raster-divider spacing independently identifies the four unit counts. The `yoru` version of `tejas/rsvp_util.py` carries trial IDs and has optional cache controls; the shared `eval/fixrsvp.py` in this checkout uses the same cleanup with no trial-ID return or read-only top-level API. The workflow uses its lower-level operations to avoid all collated caches and preserve the trial identities.

Reference: `manuscript/figures/extended_fig2.pdf` (SHA-256 `625effb84a78e72c6aa4c38b2566eb75cb7940ed8e02f6c95ef89804f8d28611`), placed on PDF page 4 of the submitted Supplementary Information. The fresh PDF matched the manuscript render at 144 dpi and had identical decoded page and raster data. Normalizing only the PDF creation-date field to the reference's local time and UTC offset gave byte equality; the command above uses Matplotlib's UTC timestamp.
