"""Estimate gaze on target from intersecting annotated camera frusta."""

import csv
import json
import math
import statistics

from gaze_views.fixations import fixation_runs
from gaze_views.prepare_gaze_rays import TRACE_TO_MODEL_AXES, prepare_rays


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def target_frusta(camera_file, annotation_dir, render_map, target):
    cameras = {c["img_name"]: c for c in json.loads(camera_file.read_text(encoding="utf-8-sig"))}
    views = []
    for path in sorted(annotation_dir.glob("*.json")):
        annotation = json.loads(path.read_text(encoding="utf-8-sig"))
        camera_name = render_map.get(annotation["imagePath"])
        if not camera_name:
            continue
        c = cameras[camera_name]
        if (annotation["imageWidth"], annotation["imageHeight"]) != (c["width"], c["height"]):
            raise ValueError(f"{path.name}: annotation dimensions differ from its camera")
        center = c["position"]
        world_x, world_y, world_z = zip(*c["rotation"])
        cones = []
        for shape in annotation["shapes"]:
            if shape["label"] != target or shape.get("shape_type") != "rectangle":
                continue
            xs, ys = zip(*shape["points"])
            left, right = [(x-c["width"]/2)/c["fx"] for x in (min(xs), max(xs))]
            top, bottom = [(y-c["height"]/2)/c["fy"] for y in (min(ys), max(ys))]
            cones.append([
                tuple(x-left*z for x,z in zip(world_x,world_z)),
                tuple(right*z-x for x,z in zip(world_x,world_z)),
                tuple(y-top*z for y,z in zip(world_y,world_z)),
                tuple(bottom*z-y for y,z in zip(world_y,world_z)), world_z,
            ])
        if cones:
            views.append((center, cones))
    return views


def ray_support(origin, direction, center, radius, views, minimum_views):
    relative = [p-o for p,o in zip(center,origin)]
    along = dot(relative, direction)
    remaining = radius**2 - max(0., dot(relative,relative)-along**2)
    if remaining <= 0 or along+math.sqrt(remaining) <= 0:
        return False
    half_chord = math.sqrt(remaining)
    domain = max(0., along-half_chord), along+half_chord
    events = []
    for camera, cones in views:
        rel = [o-c for o,c in zip(origin,camera)]
        intervals = []
        for cone in cones:
            lo, hi = domain
            for normal in cone:
                slope, intercept = dot(normal,direction), dot(normal,rel)
                if abs(slope) < 1e-10:
                    if intercept < 0:
                        lo = hi
                        break
                elif slope > 0:
                    lo = max(lo,-intercept/slope)
                else:
                    hi = min(hi,-intercept/slope)
                if lo >= hi:
                    break
            if lo < hi:
                intervals.append((lo,hi))
        merged = []
        for lo,hi in sorted(intervals):
            if merged and lo <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(hi,merged[-1][1])
            else:
                merged.append((lo,hi))
        for lo,hi in merged:
            events.extend(((lo,1),(hi,-1)))
    support = 0
    for _,change in sorted(events):
        support += change
        if support >= minimum_views:
            return True
    return False


def fused_gaze(trace):
    """Use one sample per stereo frame on the left-eye recording clock."""
    _, _, rays = prepare_rays(trace, "gaze")
    by_line = {line: (tuple(a*s for a,s in zip(ray[:3], TRACE_TO_MODEL_AXES)),
                      tuple(a*s for a,s in zip(ray[3:], TRACE_TO_MODEL_AXES)))
               for line, _, _, _, _, *ray in rays}
    times, source = [], {}
    counts = dict(binocular=0, left_only=0, right_only=0, invalid=0)
    disagreement = []
    with trace.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        frame = None

        def finish():
            timestamp, left, right = frame
            index = len(times)
            times.append(timestamp)
            if left and right:
                origin = tuple((a+b)/2 for a,b in zip(left[0],right[0]))
                vector = tuple(a+b for a,b in zip(left[1],right[1]))
                norm = math.hypot(*vector)
                if norm > 1e-8:
                    source[index] = (timestamp, origin, tuple(x/norm for x in vector))
                    counts["binocular"] += 1
                    disagreement.append(math.degrees(math.acos(max(-1., min(1., dot(left[1], right[1]))))))
                    return
            elif left or right:
                origin, direction = left or right
                source[index] = (timestamp, origin, direction)
                counts["left_only" if left else "right_only"] += 1
                return
            counts["invalid"] += 1

        for row in reader:
            if row["ViewIndex"] == "0":
                if frame is not None:
                    finish()
                frame = (float(row["elapsed_ms"]), by_line.get(reader.line_num), None)
            elif frame is not None:
                frame = (frame[0], frame[1], by_line.get(reader.line_num))
                finish()
                frame = None
        if frame is not None:
            finish()
    return times, source, counts, statistics.median(disagreement) if disagreement else None


def estimate_attention(trace, target, center, scale, camera_file, annotations, render_map, rt_ms):
    report = dict(method="multi_view_annotation_volume", eye="binocular_with_monocular_fallback", status="unavailable",
                  ttff_ms=None, scanning_ms=None, dwell_ms=None, fixations_before_target=None, verification_ms=None)
    if center is None:
        return dict(report, status="missing_target_center")
    views = target_frusta(camera_file, annotations, render_map, target)
    if len(views) < 4:
        return dict(report, status="insufficient_target_annotations", annotated_views=len(views))
    minimum = max(4, math.ceil(.6*len(views)))
    times, source, counts, disagreement = fused_gaze(trace)
    intervals = [b-a for a,b in zip(times,times[1:]) if b>a]
    gap = min(150, max(50, 1.5*statistics.median(intervals))) if intervals else 50
    candidates = [run for _,run in fixation_runs([(i,t,v) for i,(t,_,v) in source.items()],20,100,gap)
                  if len(run)>=3]
    report.update(annotated_views=len(views), minimum_consensus_views=minimum,
                  valid_gaze_fraction=len(source)/len(times) if times else None, max_gap_ms=gap,
                  frame_gaze_sources=counts, median_binocular_disagreement_deg=disagreement,
                  candidate_count=len(candidates), minimum_samples_per_candidate=3,
                  occlusion_verified=False)
    if not times or len(source)/len(times)<.7 or not candidates:
        return dict(report, status="insufficient_gaze_for_target_attention")
    matches=[]
    for i,run in enumerate(candidates):
        support=sum(ray_support(source[idx][1],direction,center,.35*scale,views,minimum)
                    for idx,_,direction in run)
        if support > len(run)/2:
            matches.append((i,run[0][1]-times[0],run[-1][1]-run[0][1]))
    if not matches:
        return dict(report, status="no_target_fixation_observed", dwell_ms=0)
    index,first,_=matches[0]
    return dict(report, status="estimated", ttff_ms=first, scanning_ms=first,
                dwell_ms=sum(duration for _,_,duration in matches), fixations_before_target=index,
                verification_ms=rt_ms-first if rt_ms is not None and rt_ms>=first else None)
