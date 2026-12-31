# Search experiment dashboard

The dashboard runs the VR search experiment from one window. It launches scenes at predefined starting poses, controls recording, logs the participant's answer and exports gaze replays and search metrics.

| File or directory | Purpose |
| --- | --- |
| [dashboard.py](dashboard.py) | Operator interface for recording, reviewing and exporting trials. |
| [v2-scenes.json](v2-scenes.json) | Links each target-present scene to its model, cameras and annotation views. |
| `local_annotations/` | Local target annotation JSON files used for gaze metrics. |
| `outputs/` | Local session manifests, recordings, replay videos and metric reports. |

## Set up the lab

Use Windows with Python and Tkinter, SteamVR and VIVE Console for the Vive Pro Eye, and the four scene variants under `WP1/outputs/3DGS outputs/v2` in the lab workspace. Each scene needs its iteration-30000 checkpoint. The [starting pose files](../initial_positions/README.md) are already in this repository.

The EyeNavGS checkout belongs in `WP3/EyeNavGS_Software` within the lab workspace. Use the lab's EyeNavGS version that supports dashboard recording controls. Its viewer takes `--trial-control-dir` and its PowerShell recorder accepts `-TrialControlDir`. The [Vive Pro Eye fork tutorial](https://github.com/Adrikinart/EyeNavGS_Software/tree/vive-pro-eye-tutorial/tutorial) covers headset and Windows build prerequisites.

From the root of this repository, set the lab path and check Tkinter:

```powershell
$workspace = 'C:\path\to\root'
$eyeNav = Join-Path $workspace 'WP3\EyeNavGS_Software'
python -m tkinter
```

If the compatible viewer is not installed yet, build and install it from its checkout with the fork's Windows build script:

```powershell
Push-Location $eyeNav
powershell -ExecutionPolicy Bypass -File .\scripts\windows\build_eyenavgs.ps1
Pop-Location
```

The dashboard looks for `install/bin/SIBR_gaussianViewer_app.exe` and `scripts/windows/record_vive_pro_eye.ps1` under that checkout. For replay export, place an installed Windows FFmpeg executable where the replay wrapper expects it:

```powershell
$replayTools = Join-Path $eyeNav 'utils\AddEyeGazeTracking\.venv\Scripts'
$ffmpeg = (Get-Command ffmpeg.exe -ErrorAction Stop).Source
New-Item -ItemType Directory -Force -Path $replayTools | Out-Null
if (!(Test-Path -LiteralPath (Join-Path $replayTools 'ffmpeg.exe'))) {
    Copy-Item -LiteralPath $ffmpeg -Destination (Join-Path $replayTools 'ffmpeg.exe')
}
```

For target-fixation metrics, copy the JSON annotation sets into `local_annotations/layoutA/TP` and `local_annotations/layoutB/TP`, relative to this folder. The scene catalog pairs each box with its calibrated camera. [Annotation folder](https://drive.google.com/drive/folders/1ukJ4Zn9AZAGyk5sgGd6mYcZAr_Jw5Dx)

## Launch the dashboard

Start SteamVR and VIVE Console, then start the dashboard from the repository root:

```powershell
$dashboard = '.\WP3 - Behavioural study in VR\search_experiments\dashboard.py'
python $dashboard --workspace $workspace --participant P01
```

To inspect a selected scene and pose before a session, start in Test mode. This example disables eye tracking for visual inspection:

```powershell
python $dashboard --workspace $workspace --participant TEST --mode test --eye-tracking none
```

Experiment mode randomizes the 20 layout, condition and pose combinations. Layout B target absent is diagnostic by default. Once you have checked that the mouse is absent, use `--confirm-b-ta` on a new experiment session to include that condition in scoring.

## Record and export

1. Click **Launch next scene**. In Test mode you can also use **Launch selected pose**.
2. With the headset focused, click **Start recording** and give the participant the search cue. Stop recording and log **Found** or **Not found** before advancing.
3. Select a saved trial and click **Replay selected** or **Metrics selected**. Use **Export all** to process the saved session. The dashboard starts the launcher and export scripts for these actions.
4. To resume reviewing a saved session, select its manifest and click **Open saved session**. Retries keep earlier attempts, and partial captures can be replayed.

Replay produces a stereo MP4. The default metrics export produces a trial JSON and a session summary without CUDA. For optional CUDA surface analysis, create a separate environment from the repository root:

```powershell
python -m venv ".\WP3 - Behavioural study in VR\.venv\metrics"
$metricsPython = (Resolve-Path ".\WP3 - Behavioural study in VR\.venv\metrics\Scripts\python.exe").Path
```

Install the CUDA-enabled PyTorch build for the lab GPU into that environment, then install the [metrics dependencies](../metrics/requirements.txt) and pass its Python executable to the dashboard. [PyTorch installation instructions](https://pytorch.org/get-started/locally/)

```powershell
& $metricsPython -m pip install -r ".\WP3 - Behavioural study in VR\metrics\requirements.txt"
python $dashboard --workspace $workspace --participant P01 --metrics-python $metricsPython
```

See the [replay guide](../replay/README.md) and [metrics overview](../metrics/README.md) for what each export contains. The [gaze processing modules](../gaze_views/README.md) describe how the metrics export reads the recorded trace.
