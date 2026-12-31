# Trial metrics

The dashboard uses the [gaze processing modules](../gaze_views/README.md) to extract gaze rays and candidate fixations from saved trials. Its standard export compares those rays with the target volume derived from calibrated annotation views. It reports the trial outcome, response time and target-attention measures when available. Run it through **Metrics selected** or **Metrics all** in the [experiment dashboard](../search_experiments/README.md).

## Optional surface analysis


The analysis matches EyeNavGS gaze to native X-AnyLabeling rectangles drawn
on WP1 renders or original photos. It writes one `metrics.json` without rendering
replay videos or image files.
## From a CSV row to an annotated pixel

1. **Recover the gaze ray.** `GazePosX/Y/Z` is the ray origin `O`.
   The normalized `GazeQX/Y/Z/W` rotates the OpenXR forward vector
   `(0, 0, -1)` into a unit direction `D`. The time column is
   `elapsed_ms` in lab traces or `Timestamp` in the Rutgers traces.
   The analysis uses the time column to detect low-angular-velocity fixations
   and selects the sample nearest each fixation's midpoint. The WP1 image
   and the gaze sample are associated by camera geometry.
2. **Estimate the point being viewed.** The gaze origin and direction are
   transformed into the scene PLY frame. With the default EyeNavGS
   Y-Invert convention, this maps `(x, y, z)` to `(x, -y, -z)` for both
   vectors. gsplat rasterizes depth along the ray to estimate the distance
   `t`. The resulting surface point is `P = O + t × D`. Low alpha or
   missing depth leaves the fixation unclassified.
3. **Project the point into each annotated view.** For a camera
   with center `C` and camera-to-world rotation `R`, convert the surface
   point with `P_camera = R.T @ (P - C)`. For positive camera Z, divide
   X and Y by Z, then apply the focal lengths and principal point. The
   Layout A / TP annotations are on the numbered **457 × 838** test renders.
   Their camera mapping and undistorted calibration give the pixel directly
   in the same grid as the rectangles. Original photo annotations instead
   use the raw camera's distortion and calibration. The undistorted grid
   is also used to compare against the reference depth and reject
   occluded projections.
4. **Vote across visible views.** Rank the annotated views by the angle
   between their viewing direction toward `P` and the participant's
   gaze direction. Use up to three in-view, depth-consistent views.
   At least two must agree that the pixel hits the target rectangle or
   that it falls outside the target. An unreviewed frame, out-of-frame
   projection or occlusion contributes no vote. By default boxes use their
   original pixel edges without padding.

Depth from Gaussian rasterization is an estimate. The pilot should
confirm the model alignment, visibility threshold and rectangle margin
before the metrics are interpreted.

## Reading the JSON

The JSON contains a `trials` array with one entry per analyzed trial.
Each entry contains six identifiers (`trial_id`, `layout`, `condition`,
`mode`, `pose` and `target_id`) and the four metrics below. The
`condition` is `TP` for target present or `TA` for target absent.
If the pose was omitted from the inputs, `pose` is `null`.

| Field | Meaning |
|---|---|
| `ttff_ms` | From trial start to the first target fixation. It is `null` if an earlier fixation could not be classified. |
| `dwell_ms` | Sum of target fixation durations when classification coverage is complete. |
| `fixations_before_target` | Number of detected fixations before the first confirmed target fixation, when the earlier classifications are known. |
| `verification_ms` | Correct response time minus TTFF when both are available. The response and trial start use the gaze trace clock. |

Unavailable metrics are written as `null`. The dashboard's default
volume-based export nests the same four metrics under `attention` in
each trial's own JSON file. See the [dashboard README](../search_experiments/README.md).
