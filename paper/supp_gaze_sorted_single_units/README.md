# Extended Data Figure 1: gaze-sorted single units

This workflow rebuilds Allen units 149, 92 and 115 on 2022-03-04, unit 154 on 2022-04-15, and unit 179 on 2022-04-06, in panel order. It uses the same eligible trials for the unordered and ordered rasters within each segment. Segments consist of five onset bins and eight 12-bin pulses at 240 Hz. Gaze positions are the trial medians after the unit-specific lag correction, projected perpendicular to the interpolated preferred orientation. The author thresholds of 0.3° reject traces with a microsaccade and medians too far from the projection line. The gaze inset shows the highest mean-response pulse, excluding the onset segment; the projection strip uses the last nonempty segment. The receptive-field inset uses the spike-triggered average at the lag of maximum spatial standard deviation of the spike-triggered energy.

## Inputs

For the three sessions above, the workflow uses the processed fixRSVP bank and all shared sidecars listed in the [ED2 README](../supp_gaze_sorted_populations/README.md#inputs), including `dpi/ddpi.csv` for session discovery. ED1 uses the ordered CID lists in the three session YAMLs of the VisionCore checkout at `8662d68`; the loader checks them before proceeding. It additionally reads `processed/<session>/datasets/{gratings,gaborium}.dset` from the same registration. The gratings bank supplies the phase at the center pixel, orientation, spatial frequency, spike counts and validity flags for the 20-lag tuning analysis (30 minimum spikes for the sine fit). Legacy gratings banks use positional CIDs when no explicit mapping is stored. The gaborium bank supplies pixels per degree, stimulus and spike data for the shared 20-lag STA/STE calculation; cluster rows follow the sorted Kilosort IDs. The original per-cell payloads, gratings summaries, geometry files and STA/STE caches are never read.

## Run on `solo`

Run from the repository root with the existing VisionCore workspace environment and registered DataYatesV1 root. The author computed STA/STE on CUDA; `--device cpu` is available but was not used for the fidelity comparison. The three freshly computed STA/STE intermediates occupy about 0.5 GB total. Each run writes to a new scratch directory.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/v1-fovea/.venv" PYTHONDONTWRITEBYTECODE=1
umask 077
scratch=$(mktemp -d "$HOME/v1-fovea/ed1-fresh.XXXXXXXX")
export MPLCONFIGDIR="$scratch/mpl" MPLBACKEND=Agg
SOURCE_DATE_EPOCH=1780936312 uv run --no-sync --offline python -m \
    paper.supp_gaze_sorted_single_units.figure --output-dir "$scratch/ed1"
uv run --no-sync --offline --with pytest python -m pytest -p no:cacheprovider -q \
    paper/supp_gaze_sorted_single_units/test_ed1.py
```

The command writes the author-style PDF, SVG and PNG as `fig1d_extended_single_cell_examples.*`, plus the manuscript `supplement1.pdf` after `manuscript.render_support.enlarge_pdf_text(..., 7.0)`. No manuscript files are written. The recorded reference creation time is optional; it only affects PDF metadata. See the ED2 README for the shared environment. Verification used PyMuPDF 1.28.0 for the text pass.

## Provenance

`figure.py` is adapted from the author's `ryan/fig1/generate_fig1d_tejas.py` on `yoru` (SHA-256 `705c8db13c85956c0252ae9ee34f5e45181093d2689555346d5d26be7faf4512`). The author versions of `eval/fixrsvp.py`, `eval/sta_ste.py` and `eval/gratings_analysis.py` are byte-identical to the ones in the branch. This generator uses their existing operations and places its fresh STA/STE intermediates in its own scratch directory.

References: `manuscript/old_figures/fig1d_extended_single_cell_examples.pdf` (SHA-256 `5969e24128bc0be01924ed0af0a3835d1fad55ce75225090e6940f89faa2e03e`) and the typography-adjusted `manuscript/figures/supplement1.pdf` (SHA-256 `7d4d173cde62a6ad5b2c108a76a430fa875e98fc834597d7a7fca8389102b2df`), placed on PDF page 2 of the submitted Supplementary Information.

In the fresh run, all pixels outside the five STA insets matched the manuscript and submitted panel crops at 144 dpi. The fresh and historical data select the same five STE peak lags (6, 6, 8, 7 and 8 bins), but the STA images differ. The three input gaborium banks have matching SHA-256 on `solo` and `yoru`. The settings or upstream input that produced the historical STA arrays are not established; the generator does not substitute those arrays.
