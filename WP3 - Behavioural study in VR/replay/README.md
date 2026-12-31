# Gaze replay

This folder turns an EyeNavGS trial recording into a side-by-side video of the left and right eye views, with a marker showing the recorded gaze.

- [replay_trial.py](replay_trial.py) prepares the recorded viewpoints for video and runs the EyeNavGS viewer to render both eyes.
- [export_gaze_replay.py](export_gaze_replay.py) adds the gaze markers and combines the eye views into one MP4.

Use **Replay selected** in the [experiment dashboard](../search_experiments/README.md) to export a saved trial. The video is saved in the trial folder.
