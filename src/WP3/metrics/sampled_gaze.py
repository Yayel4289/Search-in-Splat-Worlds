"""Metrics computed from recorded samples without GPU rendering."""
import csv
import math
import statistics

from gaze_views.fixations import fixation_runs
from gaze_views.prepare_gaze_rays import TRACE_TO_MODEL_AXES, prepare_rays


def angle(a, b):
    cosine = sum(x*y for x, y in zip(a, b))
    return math.degrees(math.acos(max(-1., min(1., cosine))))


def sampled_metrics(path, target=None):
    with path.open(newline="", encoding="utf-8-sig") as file:
        times = {0: [], 1: []}
        for row in csv.DictReader(file):
            times[int(row["ViewIndex"])].append(float(row["elapsed_ms"]))
    _, _, rays = prepare_rays(path, "gaze")
    results = {}
    for eye, name in ((0, "left"), (1, "right")):
        clock = times[eye]
        gaze = [(i, timestamp, ray[:3], ray[3:]) for _, e, i, timestamp, _, *ray in rays if e == eye]
        steps = [b-a for a, b in zip(clock, clock[1:]) if b > a]
        period = statistics.median(steps) if steps else None
        # Tolerate ordinary jitter at low rates but do not bridge missing samples.
        max_gap = min(150, max(50, period * 1.5)) if period else 50
        directions = [(i, t, direction) for i, t, _, direction in gaze]
        intervals = [(b[1]-a[1], angle(a[2], b[2])) for a, b in zip(directions, directions[1:])
                     if b[0] == a[0]+1 and 0 < b[1]-a[1] <= max_gap]
        blocks = [run[-1][1]-run[0][1] for _, run in fixation_runs(directions, 20, 100, max_gap)
                  if len(run) >= 3]
        result = dict(recorded_samples=len(clock), valid_samples=len(gaze),
                      valid_fraction=len(gaze)/len(clock) if clock else None,
                      median_period_ms=period,
                      effective_hz=(len(clock)-1)*1000/(clock[-1]-clock[0])
                      if len(clock)>1 and clock[-1]>clock[0] else None,
                      valid_adjacent_intervals=len(intervals),
                      sampled_angular_travel_deg=sum(x for _, x in intervals) if intervals else None,
                      median_sampled_angular_speed_deg_s=statistics.median(x*1000/dt for dt, x in intervals)
                      if intervals else None,
                      low_motion_candidate_count=len(blocks) if intervals else None,
                      low_motion_candidate_time_ms=sum(blocks) if intervals else None,
                      max_adjacent_gap_ms=max_gap, low_motion_minimum_samples=3,
                      low_motion_minimum_duration_ms=100, low_motion_speed_limit_deg_s=20)
        if target is not None:
            errors = []
            for _, timestamp, origin, direction in gaze:
                delta = [p-x*s for p, x, s in zip(target, origin, TRACE_TO_MODEL_AXES)]
                norm = math.hypot(*delta)
                if norm:
                    errors.append((timestamp, angle([x*s for x,s in zip(direction, TRACE_TO_MODEL_AXES)],
                                                    [x/norm for x in delta])))
            near = [t for t, error in errors if error <= 5]
            result["target_center_proxy"] = dict(cone_deg=5, minimum_error_deg=min((e for _, e in errors), default=None),
                                                  samples_within_cone=len(near),
                                                  first_sample_within_cone_ms=near[0]-clock[0] if near else None)
        results[name] = result
    return results
