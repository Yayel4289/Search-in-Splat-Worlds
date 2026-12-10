# Commands and inputs

Run the following PowerShell commands from the workspace containing
`Search-in-Splat-Worlds` and the Layout A data. Use Python 3.11 or newer,
an NVIDIA GPU, and a PyTorch installation with CUDA support. Install the
CUDA-enabled PyTorch build into the environment before installing the
metrics requirements. See the [lab setup](../LAB.md) for the shared gsplat
prerequisites.

If you are moving to a CUDA computer before real gaze data is available,
use the [synthetic recording and CUDA handoff guide](SIMULATION_AND_CUDA.md).

```powershell
$wp3 = '.\Search-in-Splat-Worlds\src\WP3'
python -m venv "$wp3\.venv\metrics"
$python = (Resolve-Path "$wp3\.venv\metrics\Scripts\python.exe").Path
# Install the CUDA-enabled PyTorch build in this environment first.
& $python -m pip install -r "$wp3\metrics\requirements.txt"
```

## Single recording

```powershell
$env:VPSS_DATA_DIR = Read-Host 'Full path to the VPSS Project folder on Drive'
$annotation = Join-Path $env:VPSS_DATA_DIR 'Annotations Test\annotations'
& $python "$wp3\metrics\analyze_search.py" `
  --scene-config "$wp3\metrics\layoutA_tp.example.json" `
  --annotation $annotation `
  --gaze .\recordings\trial.csv --output "$wp3\outputs\layoutA-2d"
```

Replace the gaze path with your recording. The example configuration uses
the Layout A / TP 30,000-iteration PLY on the mounted Drive, the numbered
test renders, and the target label `keyboard`. Use the same scene
checkpoint and initialization convention
as the recording. The output path may be a JSON filename or a directory
for `metrics.json`. By default it is written under
`WP3/outputs/<gaze-or-trials-stem>-metrics/`.

## X-AnyLabeling and scene configuration

- Save the native JSON for each reviewed image, with `imagePath`,
  `imageWidth`, `imageHeight` and `shapes`. Use `rectangle` shapes
  for object boxes and the same target label across views.
- For numbered test renders, the scene config maps every render filename
  to the corresponding camera image in `cameras.json`. Dimensions must
  match the render. For original photos, join by filename stem and use
  the raw COLMAP dimensions. Empty annotation files contribute no vote
  unless the annotator explicitly sets `flags.target_not_visible` to `true`.
- `--scene-config` provides a JSON `scenes` map. Each entry supplies
  `model`, `cameras` and `colmap_undistorted`, plus `render_camera_map`
  for numbered renders or `colmap_raw` for original photos. COLMAP paths
  refer to binary model directories containing `cameras.bin` and
  `images.bin`. Relative paths are resolved from the config file, or
  from an optional `data_root` that can reference an environment variable
  such as `VPSS_DATA_DIR`.

The Layout A mapping was verified for all 26 held-out renders by matching
each render's companion image in `test/ours_30000/gt` pixel-for-pixel to
the undistorted WP1 image with the same camera. For example, `00001.png`
uses the camera for `frame_000008.jpeg`.
- For multiple scenes, optionally set `annotation_subdir` relative to
  `--annotation`. Set `target` in the scene entry to omit `--target`
  in single-trial mode. Set `aois_complete` to `true` only if all relevant
  AOI labels are annotated consistently across the reviewed views.
- `trace_frame` defaults to `model_y_invert`. Use `model` only for gaze
  coordinates already in the PLY frame. Verify the setting with a
  known-object fixation from the actual recording setup.

## Timing and settings

Select one of `--gaze` or `--trials`. With `--gaze`, a sole scene is
inferred unless `--scene` is passed. The file is treated as a target-present
demo unless `--target-absent` or `--kind experiment` is supplied.
`--start-ms` and `--end-ms` default to the first and last sample.
For an experiment, provide the real `--start-ms` and a synchronized
`--response present|absent --response-ms TIME`. For a timeout use
`--response timeout` and the deadline as `--end-ms`. `--participant`
and `--clutter low|high` identify the condition.

For `--trials`, paths in the `trace` column are relative to the trial table:

```csv
trial_id,participant,scene,target_id,target_present,clutter,trace,start_ms,end_ms,response,response_ms,kind
pilot01,P01,layoutA_tp,cup,TP,low,recordings/pilot01.csv,1200,31200,present,5600,experiment
```

`--settings` accepts a JSON file with overrides. Defaults use the left
eye, a velocity limit of 20°/s, a minimum fixation duration of 100 ms,
a maximum within-fixation gap of 50 ms and a minimum valid gaze fraction
of 0.70. `margin_px` is 0, `min_depth_alpha` is 0.5 and
`depth_rel_tolerance` is 0.03. The last two set depth confidence and the
allowed reference depth difference relative to camera Z. Experimental
bootstrap defaults are 2,000 replicates and seed 42.

For formulas and JSON fields, see [Metrics export](README.md).
