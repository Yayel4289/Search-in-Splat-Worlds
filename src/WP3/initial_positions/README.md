# Initial positions pilot report

This directory contains the English PowerShell launcher and the current set of five calibrated starting poses per scene. The dashboard reads these JSON files directly. The four v2 models are under WP1/outputs/3DGS outputs/v2 in the enclosing workspace.

## Pilot checks on 15 December 2026

[Pilot report PDF](initial_positions_pilot.pdf)

The pilot checked that a standing participant could search from a fixed position, that the tabletop appeared at a comparable height across scene variants and that the starting directions gave a range of search demands. The five Layout A TP screenshots used in the presentation are in `assets/initial pos imgs` at workspace level. These runs were technical checks for view quality and the workflow. They are separate from the participant data planned for analysis.

| Check | Observation and decision |
|---|---|
| Layout A TP | Retained the variety of starting views, including a start with the table behind the participant and views from opposite sides. |
| Layout A TA | Some starting views looked too low or too close to the table. Rebuilt the poses using local capture cameras and aligned the scale to A TP using the same table edge. |
| Standing height | Replaced the earlier capture median with a nominal standing reference of 1.65 m. The fitted tabletop provides the common 0.85 m eye clearance. |
| Distant viewpoints | Accepted the B TP distant start at about 2.40 m from the estimated table center and incorporated it as pose 01. Other distant candidates were reported inside walls and were dropped. |
| Layout B TP | Pose 03 starts to the right of pose 01 with the table behind. Views 04 and 05 were moved inwards after a left turn exposed a wall or black view. The revised 05 remains across the table to the left of pose 01. The later revisions were checked geometrically. |
| Layout B TA | Available in Test for diagnostic inspection. Verify the absence of the mouse before scoring it as a target-absent condition. |

Use the revised JSON files in `poses/` as the operational set. The archived runs preserve the exact pose JSON used at the time, so earlier feedback can be traced to its revision.

## Launch a specific pose manually

Run from the ISIA106_2027 workspace with SteamVR active:

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File '.\Search-in-Splat-Worlds\src\WP3\initial_positions\Launch-Pose.ps1' -Layout layoutB -Condition TP -Pose 3

For randomized research trials use the [experiment dashboard](../search_experiments/README.md).

## Parameters

| Launcher parameter | Meaning |
|---|---|
| Layout, Condition, Pose | layoutA or layoutB, TP or TA, and the number 1–5. Together they select the scene and pose JSON. |
| Downscale | VR render resolution divisor. Defaults to 2. |
| EyeTracking | Defaults to none for manual inspection. The dashboard uses htc for the Vive Pro Eye unless configured otherwise. |
| TraceDirectory | Optional trial directory for raw recordings and viewer logs. |
| ControlDirectory | Optional dashboard command directory. Leave it unset when manually using the viewer controls. |

The launcher selects iteration 30000. The pose JSON contains the fixed binocular center in eye_scene_xyz, the OpenXR translation and XYZW rotation, and the model scale in units per metre. The approximate standing eye height is 1.65 m, with a fitted tabletop clearance of 0.85 m. These are geometric calibration values, not a physical measurement of the participant. table_yaw_from_initial_deg gives the estimated table azimuth, positive to the left. TP files can also include the estimated keyboard bearing and pitch. The head can rotate while the binocular center remains fixed.

## Calibration and pilot notes

SceneSpawn estimated scale and vertical from the source cameras and Gaussian point clouds. The current poses use a fitted tabletop plane as a common eye-height reference. Layout A TP and TA were also matched by the short side of the same table, measured at 3.04636 and 3.24202 scene units respectively. A TP uses 3.053582 units per metre and A TA uses 3.249709. See the [tabletop comparison](layoutA-tabletop-scale.jpg).

The targets are the keyboard in Layout A and the mouse in Layout B. The B TP set starts with the accepted distant pose (01). Pose 03 starts to the right of 01 with the table behind the participant. Following a report of black views when turning left, 04 and 05 were shifted inwards using local capture cameras. Pose 05 remains across the table on the left side relative to 01. The estimated mouse center and its bearing from each spawn use the B TP image annotations. B TA remains diagnostic until mouse absence is confirmed across the scene. The [Layout A TP pilot record](layoutA-TP.md) documents the earlier, lower-height trials.

The trial viewer is under WP3/EyeNavGS_Software. The dashboard requires the build that implements --trial-control-dir. Build it from the workspace with:

    cmake --build .\WP3\EyeNavGS_Software\build --config Release --target SIBR_gaussianViewer_app
