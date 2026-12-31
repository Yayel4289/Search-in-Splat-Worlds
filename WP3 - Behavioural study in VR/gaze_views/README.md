# Gaze processing for VR trials

These modules process the EyeNavGS gaze recordings used by the experiment.

| Module | Role |
| --- | --- |
| [prepare_gaze_rays.py](prepare_gaze_rays.py) | Reads the recording and converts gaze positions and orientations into rays. |
| [fixations.py](fixations.py) | Groups relatively stable gaze samples into candidate fixations. |
| [gaze_scene.py](gaze_scene.py) | Reconstructs camera views and renders scene depth for the optional surface-based analysis. |

Choose **Metrics selected** or **Metrics all** in the [experiment dashboard](../search_experiments/README.md) to analyse recorded trials. The standard export uses the gaze-ray and fixation modules. See the [metrics overview](../metrics/README.md) for the exported measures and the optional surface analysis.