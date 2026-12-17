# EyeNavGS gaze replay

The [experiment dashboard](../search_experiments/README.md) calls [replay_trial.py](replay_trial.py) to render both eye views, then [export_gaze_replay.py](export_gaze_replay.py) to merge them and draw an orange square on valid, in-frame gaze samples. The wrapper resamples a copy of the stereo trace at 30 fps for video. Metrics use the original CSV and its original timestamps.

Select a run in the dashboard and click **Replay selected**, then **Play gaze replay**. **Replay all** exports every eligible recording in the selected session. The merged MP4 and replay log go into the run directory. Rendering uses the installed EyeNavGS desktop viewer and its existing FFmpeg binary. SteamVR is unnecessary for export.
