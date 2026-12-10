# WP3 metrics from 2D annotations

The analysis matches EyeNavGS gaze to native X-AnyLabeling rectangles drawn
on WP1 renders or original photos. It writes one `metrics.json` without rendering
replay videos or image files. See [Commands and inputs](COMMANDS.md) for
setup, the annotation convention, and the scene configuration for Layout A.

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

| Field | Meaning |
|---|---|
| `ttff_ms` | From trial start to the first target fixation. It is `null` if an earlier fixation could not be classified. |
| `observed_first_target_ms` | Onset of the first confirmed target hit. This may also be available when exact TTFF is unknown. |
| `dwell_ms` | Sum of target fixation durations when classification coverage is complete. |
| `observed_target_dwell_ms` | Sum of confirmed target fixation durations. With partial coverage this is a lower bound. |
| `fixations_before_target` | Number of detected fixations before the first confirmed target fixation, when the earlier classifications are known. |
| `classified_fixations`, `unclassified_fixations`, `annotation_coverage_fraction` | Classification coverage and its components. `unclassified_reasons` distinguishes poor gaze, missing annotations, unavailable gaze depth and insufficient or disagreeing views. |
| `rt_ms`, `verification_ms` | Response time on correct trials and `RT - TTFF` when both inputs are available. The response and trial start use the gaze trace clock. |
| `stationary_entropy_bits`, `transition_entropy_bits`, `revisits` | AOI sequence measures for complete, consistently labelled views when every fixation has a resolved AOI. |

`trials` is the per-trial array. The file also records the scene
configuration and analysis settings. Experimental trials additionally
contribute to condition summaries and paired contrasts. The old
`outputs/truck-metrics/metrics.json` is a historical box-3D result.
