# Extended Data Figure 3: reproduce the analysis inputs

The frozen renderer (`manuscript.render_extended_fig3`) reads the approved plot inputs in `manuscript/analysis/extended_fig3/`. The separate `paper.supp_twin_saccade_modulation.ed3` workflow regenerates those inputs from the selected checkpoint and processed FIXRSVP data. It does not update the frozen inputs, the manuscript statistics, or the PDF. It adapts the September 2026 ED3 diagnostic, 725-unit revision and A–H/three-bin previews, and uses the existing Yates Lab VisionCore inference, decomposition and plotting calculations. The older 773-unit isolated-saccade supplement is a different analysis.

## Input inventory

- **VisionCore checkout:** use the source containing this workflow, the selected parent YAML (`paper/model_selection/configs/multi_240_long_split3_dekel35_allgratings.yaml`), the corresponding per-session YAMLs under `experiments/dataset_configs/sessions/`, and the frozen ED3 cohort CSV. Only the `(session, cid)` columns of the frozen CSV enter the analysis. They are the approved Figure 4 all-available population (725 units, 15 sessions); membership is fixed here and is not derived from FIXRSVP quality or cached ED3 measurements.
- **Selected checkpoint:** `NO_PHASE_R1_s201`, `epoch=03-val_bps_overall=0.6210.ckpt`, SHA-256 `e70f287462155607a96c7d23d9d56e347111319aa48cafd3f54fe88dd4484cb9`. It embeds the model specification and checkpoint readout CIDs. The parent data YAML is also hash-checked. Training, the earlier empirical covariance cache, Figure 3 scores and the Figure 4 result bundle are not needed to infer the ED3 components from these inputs.
- **Processed data, for each of the 15 sessions:** under `$DATA_ROOT/<session>/`, supply `datasets/fixrsvp.dset` (including native stimulus, binned observations, eye/DPI and trial/PSTH covariates) and `saccades/saccades.json` (the original detector records). Inference also needs `qc/amp_truncation/truncation.npz` and `ephys_metadata.json` (sample-rate and block timing). Keep `osp/osp.npz` for Logan or `ks4/sorter_output/{spike_times,spike_clusters,spike_templates,amplitudes}.npy` for the Allen Kilosort sessions. The existing data filter recomputes the missing-spike mask from these processed QC/sorter inputs; `fixrsvp.dset` and detections alone cannot recover that mask. The patched data loader below does not require MATLAB experiment structs. No other stimulus banks or raw recordings are read by this workflow.

Use only trusted checkpoint and dataset files. They use PyTorch serialization and are loaded with `weights_only=False`.

## Environment and portably loading the processed files

Run from the VisionCore checkout with Python 3.12 and the project's data extra (`uv sync --locked --extra data` for a fresh environment). The lab check used NumPy 1.26.4 and PyTorch 2.10.0+cu128. Inference requires CUDA with TF32 disabled. Select an authorized GPU through `CUDA_VISIBLE_DEVICES`; the code uses the first visible device and does not fall back to the CPU.

The locked [DataYatesV1](https://github.com/Yates-Lab/DataYatesV1) version chooses its registry at import by hostname and normally requires MATLAB structs even when it only reads processed files. Apply the accompanying path-only patch to a **private copy** of its locked source, then make that copy importable via `PYTHONPATH`. This changes path resolution, not the QC or temporal-basis implementation loaded by VisionCore. On the historical lab hosts, `components --mat-root "$MAT_ROOT"` also works with the unpatched dependency if the original structs are available. Assembly from existing caches does not import DataYatesV1.

```bash
repo="$PWD"  # VisionCore root
scratch=$(mktemp -d)
git clone https://github.com/Yates-Lab/DataYatesV1 "$scratch/DataYatesV1"
git -C "$scratch/DataYatesV1" checkout --detach 3c08be651356cb768cf94d1d37a896e75672154a
git -C "$scratch/DataYatesV1" apply "$repo/paper/supp_twin_saccade_modulation/datayatesv1-ed3.patch"
export PYTHONPATH="$repo:$scratch/DataYatesV1${PYTHONPATH:+:$PYTHONPATH}"
export NVIDIA_TF32_OVERRIDE=0
# Set CUDA_VISIBLE_DEVICES for the GPU assigned to this job.

ed3() { uv run --no-sync python -B -m paper.supp_twin_saccade_modulation.ed3 "$@"; }
# With an existing external VisionCore uv environment, use
# `uv run --project "$UV_PROJECT" --no-sync python -B -m ...` instead.
```

## Regenerate components, then assemble ED3

Set `DATA_ROOT` to the processed root and `CHECKPOINT` to the selected file above. To rebuild only the missing Logan components, pass the two session names explicitly. To create replacements for the 13 original ED3 session components as well, use the complete list from the frozen cohort CSV in a fresh destination. Use the selected checkout and input checkpoint for both commands.

```bash
ed3 components --data-root "$DATA_ROOT" --checkpoint "$CHECKPOINT" \
  --session Logan_2020-02-29 --session Logan_2020-03-06 --out "$scratch/logan"

# Optional: regenerate all 15 ED3 session caches in one invocation (Bash).
mapfile -t sessions < <(uv run --no-sync python -B -c '
import csv
with open("manuscript/analysis/extended_fig3/complete_725_units.csv") as f:
    print(*sorted({r["session"] for r in csv.DictReader(f)}), sep="\n")
')
selection=()
for session in "${sessions[@]}"; do selection+=(--session "$session"); done
ed3 components --data-root "$DATA_ROOT" --checkpoint "$CHECKPOINT" \
  "${selection[@]}" --out "$scratch/sessions"
```

Each output session contains `components.npz`, `results.json` and `manifest.json`. Inference reuses the original native 240 Hz FIXRSVP extractor and full checkpoint readout order, including CIDs outside the ED3 cohort. The extractor audits the forward identities and original stimulus history. The new results sidecar does not rebuild the historical supplement's CCnorm/gallery metadata. An existing session output directory is never overwritten; if a job leaves a partial result, use a new destination for that session.

```bash
ed3 assemble --data-root "$DATA_ROOT" --sessions "$scratch/sessions" \
  --out "$scratch/arrays" --check-frozen

# Alternatively, reuse the existing 13 original components, with a separate
# root for the two Logan caches (recovered or regenerated above).
ed3 assemble --data-root "$DATA_ROOT" --sessions "$ORIGINAL_SESSIONS" \
  --logan-sessions "$LOGAN_SESSIONS" --out "$scratch/cached-arrays" --check-frozen
```

`--sessions` and `--logan-sessions` name directories that contain `<session>/components.npz` and its sidecars. Both historical manifest variants are supported. Assembly verifies cache and processed-source hashes and matches the native time/trial/PSTH indices and CID observations against the `.dset`. It considers all finite detector onsets that map to native bins. It averages complete supported −100 to +200 ms windows without smoothing, keeps Allen `2022-04-06` CID 98 as the example, and uses a 400-resample trial bootstrap. Panel B is smoothed over three native bins (12.5 ms). The two heatmaps share gain-peak order; ties retain the original CSV text order for CIDs. The held-out score uses trial-disjoint folds and counts support across the full trial series. The tool also writes the completed CSV, descriptive summary, metadata and derived TeX to the requested new output directory. Plotting and library import caches are isolated in temporary scratch.

`--check-frozen` checks reference digests, array keys and values, cohort rows, recomputed statistics and the manuscript TeX. Integer/Boolean/string arrays and identifiers are compared exactly, and floating values are compared with `atol=1e-7`, `rtol=1e-6`, including matching NaNs. Container hashes can differ even when arrays match. The historical summary includes elapsed time, prior-diagnostic comparisons and cache provenance that do not enter the statistics. The frozen renderer still expects its checked-in files and hashes; use `uv run --no-sync python -B -m manuscript.render_extended_fig3 --check-stats` to audit them. Do not replace them with scratch files.

## Release boundary

The processed files and checkpoint are inputs, not outputs of this workflow. It does not reconstruct the native `.dset` files, the saved detector fits, spike sorting or amplitude-truncation QC from raw recordings. It also takes the approved Figure 4 cohort as an input instead of regenerating Figure 4 eligibility from grating measurements. The bounded repository check replayed assembly from the existing 13+2 caches and verified processed-only preprocessing for the example and both Logan sessions without running GPU inference. A clean-room data release and cross-hardware inference have not been tested.

For Figshare, the existing frozen arrays support rendering only. A release that claims regeneration from processed inputs would need the selected checkpoint and all 15 sessions' processed inputs and QC/sorter sidecars listed above, or stable links to those exact files, with a session-level checksummed inventory and redistribution approval. Alternatively the 15 component triplets plus the corresponding `.dset`/detector data support the cached assembly route, which is a narrower entry point. Neither temporary diagnostic scripts nor plot binaries are needed to reproduce the arrays.
