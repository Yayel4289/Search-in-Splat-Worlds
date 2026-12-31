# Starting poses

[Launch-Pose.ps1](Launch-Pose.ps1) opens the selected scene in EyeNavGS at a predefined starting position and orientation. It takes the layout, target condition and pose number, then loads the matching pose file.

[poses/](poses/) contains five JSON files for each combination of Layout A or B and target present (TP) or target absent (TA). Each file stores the position, orientation and scale used to place the participant in the scene.

The [experiment dashboard](../search_experiments/README.md) uses this launcher when starting a trial.
