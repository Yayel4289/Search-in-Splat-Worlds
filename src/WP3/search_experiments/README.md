# Search experiment dashboard

## Pilot checks on 15 December 2026

[Dashboard pilot report PDF](dashboard_pilot.pdf)

The pilot exercised scene launch, manual start and stop, retries, recovery of archived attempts, stereo gaze replay and metric export. The session manifests record successful saves, partial recordings and interrupted attempts. Treat them as workflow checks rather than final participant results.

| Tested workflow | Evidence or current behavior |
|---|---|
| Launch and retry | OpenXR focus is reflected in the dashboard. Each retry has a numbered attempt suffix and preserves the earlier files. |
| Response capture | Found and Not found start blank. Stop saves immediately, and a response is required before the next scene. The response is classified using target presence. |
| Headset removed | Sustained focus loss stops capture and stores the available data as partial. These recordings can be replayed and are excluded from metrics. |
| Replay from a real trace | The Layout A TA pose 01 replay from session P01_20261215_171304_c13c, trial-002, produced the merged left and right eye video used for the presentation preview. |
| Performance and attention | The Layout B TP mouse pilot exported RT, TTFF, target dwell, fixations before target and verification. The Layout A TP run with a reported mouse was excluded from target-success scoring for the keyboard task. |
| Session reopening | Every launch creates a new active session. Previously saved sessions and attempts can be opened from the archive picker. |

The observed gaze rate was about 10.6 Hz per eye in a reviewed pilot. The response timestamp includes operator delay. Report target-attention values as estimates from the annotation volume, which does not check occlusion.

Start SteamVR and the Vive Pro Eye, then launch from the ISIA106_2027 workspace:

    & 'C:\ProgramData\Anaconda3\python.exe' '.\Search-in-Splat-Worlds\src\WP3\search_experiments\dashboard.py' --participant P01

The dashboard uses Tkinter and the Python standard library. The updated EyeNavGS Release build supplies the viewer and recording controls. For visual setup only, add --eye-tracking none. Keep the desktop window and outputs out of the participant's view.

If the source checkout is outside the lab workspace, pass `--workspace 'C:\path\to\ISIA106_2027'`. The folder must contain the installed EyeNavGS viewer under `WP3/EyeNavGS_Software` and the four v2 scene checkpoints under `WP1/outputs/3DGS outputs/v2`. Experiment checks the four checkpoints and all starting poses before opening a session. Test can open an available scene while other checkpoints are missing.

The left panel shows the active trial, recording state, and session progress. The right panel groups individual and bulk exports. Scene identity and starting parameters are visible by default and can be collapsed.

## Run a session

Choose **Test** or **Experiment** in the top bar before launching the first scene. In Test, select the layout and **Target present** or **Target absent**. The object name follows the layout. Use **Launch selected pose** for an individual pose, or **Launch next scene** to advance through poses 01–05 of the selected block. Switch blocks after closing the active scene. Both modes include B TA. The selected mode is saved in the trial manifest and metrics. The startup default is Experiment and can be overridden with `--mode test`.

1. Select **Launch next scene**. Experiment randomizes all 20 entries across A TP, A TA, B TP and B TA without replacement. Consecutive trials cannot share the same scene or pose number, or both start with the participant facing away. Three consecutive trials cannot share the same layout.
2. The operator panel shows the target, model, condition, pose, eye center, height, orientation and scale. Ask the participant to find the **keyboard in Layout A** or the **mouse in Layout B**, in either condition. **Previous trial** relaunches the preceding entry. **Retry scene** relaunches the current entry. These controls are available outside active recording. A repeat gets its own attempt suffix and preserves earlier CSVs and exports.
3. Wait until the participant is ready. Click **Start recording** and give the search cue when the status reads **Recording**. EyeNavGS rejects start if the headset is not focused.
4. The response starts blank and offers only **Found** and **Not found**. **Stop recording** stops capture immediately even when the response is blank. The dashboard requires a response before launching another trial. Found is a hit in TP and a false alarm in TA. Not found is a miss in TP and a correct rejection in TA. **Skip trial** closes an unrecorded scene and records its status.
5. Select a saved trial for **Replay** or **Metrics**. **Replay all**, **Metrics all** and **Export all** process saved trials in the current session without launching new experiments.

B TA runs start as diagnostic and support recording and replay. Verify in Test that the mouse is absent, then start a new session with `--confirm-b-ta` to include B TA in behavioral metric exports and performance summaries.

Use **Rename run** to save an operator label for the selected run. The technical ID and artifact filenames stay stable so CSV, replay and metrics remain linked. **Open saved session** loads an earlier `operator_manifest.json` from `outputs`. **Return to active session** restores the current trial queue. **Play gaze replay** opens the merged left/right video with the orange gaze marker in the default Windows player. **View metrics** opens the generated report inside the dashboard.

During recording, two continuous seconds without OpenXR focus trigger a stop and save the available CSV as a partial run. This also covers other causes of focus loss because the application uses the OpenXR session state. Partial runs support replay and are excluded from metrics. After removing the headset, wait for the trial to show **partial** before launching another scene.

## Output names

Each session has a unique directory under outputs. The participant code and timestamp appear in the session directory name. When a pose is launched, its directory is named from the layout, condition and pose number. Every attempt gets its own run directory, such as `layoutB-TP-pose-03/trial-001` or `layoutB-TP-pose-03/trial-001-attempt-02`.

| Output | Path inside the session |
|---|---|
| Random order, model paths, pose parameters, outcomes and sample boundaries | operator_manifest.json |
| Saved eye-tracking CSV | layoutB-TP-pose-03/trial-001/trial-001.csv |
| Raw viewer files and logs | layoutB-TP-pose-03/trial-001/raw/ |
| Merged eye video with gaze and export log | layoutB-TP-pose-03/trial-001/trial-001_gaze_merged.mp4, trial-001_replay.log |
| Metrics and analysis log | layoutB-TP-pose-03/trial-001/trial-001_metrics.json, trial-001_metrics.log |

The existing local sessions were migrated to this layout. **Open saved session** can also read older manifests imported from another installation.

Replay uses the existing desktop viewer. The [replay wrapper](../replay/replay_trial.py) samples a copy of the stereo trace at 30 fps, and the [gaze exporter](../replay/export_gaze_replay.py) uses the existing EyeNavGS FFmpeg binary to draw the orange square on valid, in-frame gaze samples and merge both eye views. The raw CSV remains unchanged. Metrics use the first and last left-eye sample as operator-triggered trial bounds. The response time is the last sample for a Found or Not found response. This includes operator reaction delay and is not an independently timestamped participant response.

## Metrics inputs

**Found** means the participant reported finding the assigned target. This is a behavioral response. A documented mismatch is retained alongside the original button response, and the run is excluded from target-success and hit reaction-time summaries.

The default export works directly from the raw CSV without CUDA. It reports sample rate, valid gaze fraction, angular movement between consecutive valid samples and low-motion candidates per eye. These candidates require at least three samples within the configured velocity limit. The admissible gap adapts to the median sample interval, up to 150 ms, and never bridges invalid samples. When a 3D target center was saved in the pose, the report also gives proximity to that estimate within a 5° cone. This is an angular proxy rather than a verified fixation on the target. For surface-based AOI metrics, supply `--metrics-python` to enable the optional CUDA export.

Metrics export also writes `performance_summary.json` in the session directory. It reports hits, misses, false alarms, correct rejections, timeouts, accuracy with its denominator, and mean and median RT for correct responses. The first eligible exported attempt per assigned trial is used.

The default `attention` report checks gaze rays against the volume supported by the target boxes in the calibrated cameras. For each stereo frame it averages the origins and normalizes the sum of the two gaze directions when both are valid. If only one eye is valid, it uses that eye. The report counts binocular, left-only, right-only and invalid frames separately. Trial bounds use the left-eye clock. At least three consecutive valid frames and support from at least 60% of annotated views (minimum four) are required. A candidate is counted on the target if a majority of its samples intersect the supported volume. TTFF is the onset of the first matching candidate, scanning equals TTFF, dwell sums the observed matching durations, and verification equals correct RT minus TTFF. This method estimates target attention without checking occlusion. Missing observations or insufficient data yield null. A target-absent trial has no target-attention values. The optional CUDA surface export remains separate and still uses its own eye setting.

The dashboard defaults to [v2-scenes.json](v2-scenes.json) and the Git-ignored `local_annotations` directory. Both downloaded sets contain 26 numbered test images. The camera mapping was checked against the ground-truth frames and undistorted source images.

| Scene | Available annotation | Export |
|---|---|---|
| A TP | Keyboard | Behavioral metrics and estimated keyboard attention |
| A TA | No annotation set in the download | Behavioral metrics |
| B TP | Mouse | Behavioral metrics and estimated mouse attention |
| B TA (confirmed) | Target absent | Behavioral metrics |

Download or refresh the labels from [the annotation folder on Google Drive](https://drive.google.com/drive/folders/1ukJ4Zn9AZAGyk5sgGd6mYcGzAr_Jw5Dx). Keep the JSON files in `local_annotations/layoutA/TP` or `local_annotations/layoutB/TP`. The catalog can be tracked in Git. The downloaded labels stay local. Behavioral reports contain trial times, response, outcome and the valid-gaze fraction. If AOI analysis is unavailable, the report records the reason and any analysis error remains in the metrics log.

A fresh dashboard starts a new session and shows its name under **Active session**. The **Saved sessions** selector lists earlier sessions, including empty sessions and attempts without a recording. The archive is opened only after selecting a session and clicking **Open saved session**. The run selector lists every launched attempt. For a run without a recording, use **Open run folder** to inspect the available logs. Replay and metrics require a saved CSV. **Return to active session** restores the current trial queue.

Provide a scene catalog with keys layoutA_tp, layoutA_ta and layoutB_tp, using the exact v2 iteration-30000 models and corresponding camera and COLMAP files. Provide the annotation root and a Python environment set up for the existing [metrics pipeline](../metrics/COMMANDS.md). The legacy example catalog points to a different checkpoint. The dashboard checks the model path before invoking analysis.

    & 'C:\ProgramData\Anaconda3\python.exe' '.\Search-in-Splat-Worlds\src\WP3\search_experiments\dashboard.py' --participant P01 --metrics-python 'C:\path\to\metrics\Scripts\python.exe' --scene-config 'C:\path\to\v2-scenes.json' --annotations 'C:\path\to\annotations'

If a viewer command times out, close the viewer window and review the run logs. The manifest retains completed trials and interrupted attempts.
