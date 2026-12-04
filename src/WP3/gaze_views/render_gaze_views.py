"""Export an object-anchored raw trajectory and fixation scanpath for one eye."""

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

from gaze_scene import GaussianScene, TRACE_TO_MODEL, replay_camera
from prepare_gaze_rays import prepare_rays


def load_eye(trace, eye, limit):
    with trace.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        time_column = "elapsed_ms" if "elapsed_ms" in reader.fieldnames else "Timestamp"
        all_rows = list(reader)
    selected = [(row, all_rows[i + 1] if i + 1 < len(all_rows) else row)
                for i, row in enumerate(all_rows) if int(row["ViewIndex"]) == eye]
    samples, _, rays = prepare_rays(trace, "gaze")
    count = len(selected) if limit is None else min(limit, len(selected))
    if not count:
        raise ValueError("Il CSV non contiene campioni per l’occhio selezionato.")
    origins = np.full((count, 3), np.nan)
    directions = origins.copy()
    for _, view, index, _, _, *ray in rays:
        if view == eye and index < count:
            origins[index] = TRACE_TO_MODEL @ ray[:3]
            directions[index] = TRACE_TO_MODEL @ ray[3:]
    if not np.isfinite(directions).any():
        raise ValueError("Nessun raggio di gaze valido per questa selezione.")
    times = np.array([float(row[time_column]) for row, _ in selected[:count]])
    return selected[:count], times, origins, directions, samples[eye]


def fixation_events(directions, times, points, threshold, minimum_ms, max_gap_ms):
    from pymovements.events.detection import ivt

    events = []
    usable = np.flatnonzero(np.isfinite(directions).all(axis=1))
    steps = np.diff(times[usable])
    breaks = (np.diff(usable) != 1) | (steps <= 0) | (steps > max_gap_ms)
    runs = np.split(usable, np.flatnonzero(breaks) + 1)
    for group, run in enumerate(runs):
        if len(run) < 2:
            continue
        previous, current = directions[run[:-1]], directions[run[1:]]
        cross = np.linalg.norm(np.cross(previous, current), axis=1)
        dot = np.einsum("ij,ij->i", previous, current)
        speed = np.degrees(np.arctan2(cross, dot)) * 1000 / np.diff(times[run])
        # I-VT uses the norm of two velocity components. The great-circle
        # speed is already a scalar, so represent it as (speed, 0).
        speeds = np.column_stack((np.r_[speed[0], speed], np.zeros(len(run))))
        microseconds = np.rint(times[run] * 1000).astype(np.int64)
        detected = ivt(
            speeds, timesteps=microseconds, velocity_threshold=threshold,
            minimum_duration=round(minimum_ms * 1000),
        )
        for onset, offset in detected.frame.select("onset", "offset").iter_rows():
            start = run[np.searchsorted(microseconds, onset)]
            end = run[np.searchsorted(microseconds, offset)]
            middle = (times[start] + times[end]) / 2
            observed = run[(run >= start) & (run <= end)]
            anchored = observed[np.isfinite(points[observed]).all(axis=1)]
            anchor = None
            if len(anchored):
                anchor = int(anchored[np.argmin(np.abs(times[anchored] - middle))])
            events.append((len(events) + 1, group, int(start), int(end), anchor,
                           (offset - onset) / 1000))
    return events


def project(points, view, intrinsics, depth_map, alpha_map, output_size, alpha_min, tolerance):
    camera = points @ view[:3, :3].T + view[:3, 3]
    anchored = np.isfinite(camera).all(axis=1)
    forward = anchored & (camera[:, 2] > 0)
    states = np.full(len(points), "no_anchor", dtype=object)
    states[anchored] = "behind_camera"
    states[forward] = "out_of_frame"
    pixels = np.full((len(points), 2), -1, dtype=np.int32)
    projected = camera[forward] @ intrinsics.T
    projected = projected[:, :2] / projected[:, 2, None]
    in_frame = ((projected >= 0) & (projected < output_size)).all(axis=1)
    indices = np.flatnonzero(forward)[in_frame]
    pixels[indices] = np.floor(projected[in_frame]).astype(np.int32)
    x, y = pixels[indices].T
    depth = depth_map[y, x]
    has_depth = (alpha_map[y, x] >= alpha_min) & np.isfinite(depth) & (depth > 0)
    states[indices] = "no_scene_depth"
    states[indices[has_depth]] = "occluded"
    visible = has_depth & (camera[indices, 2] <= depth + tolerance)
    states[indices[visible]] = "visible"
    return pixels, states


def xyz_or_none(vector):
    return vector.tolist() if np.isfinite(vector).all() else None


def write_visibility_header(file, args, image_size, output_size, fps,
                            times, origins, directions, points, events):
    metadata = {
        "schema_version": 1,
        "trace": str(args.trace),
        "model": str(args.model),
        "eye": args.eye,
        "source_video": str(args.video) if args.video else None,
        "render_size_px": image_size,
        "output_size_px": output_size,
        "output_fps": fps,
        "pixel_coordinates": "x, y from top left of output frame",
        "world_coordinates": "3DGS model coordinates",
        "camera_coordinates": "OpenCV: x right, y down, z forward",
        "trail_ms": args.trail_ms,
        "alpha_min": args.alpha_min,
        "occlusion_tolerance_model_units": args.occlusion_tolerance,
    }
    samples = [{
        "sample_index": index,
        "timestamp_ms": float(time),
        "ray_origin_world": xyz_or_none(origins[index]),
        "ray_direction_world": xyz_or_none(directions[index]),
        "anchor_world": xyz_or_none(points[index]),
    } for index, time in enumerate(times)]
    fixations = [{
        "fixation_id": number,
        "start_sample_index": start,
        "end_sample_index": end,
        "onset_ms": float(times[start]),
        "offset_ms": float(times[end]),
        "duration_ms": float(duration),
        "anchor_sample_index": anchor,
    } for number, _, start, end, anchor, duration in events]
    file.write("{")
    for key, value in (("metadata", metadata), ("samples", samples), ("fixations", fixations)):
        file.write(f'"{key}":')
        json.dump(value, file, allow_nan=False, separators=(",", ":"))
        file.write(",\n")
    file.write('"frames":[\n')


def frame_visibility(index, source_frame, time, fps, view, intrinsics,
                     pixels, states, raw_start, completed, active_fixation):
    def projection(sample):
        if sample is None:
            return {"status": "no_anchor", "pixel_xy": None}
        pixel = pixels[sample]
        return {
            "status": states[sample],
            "pixel_xy": pixel.tolist() if pixel[0] >= 0 else None,
        }

    return {
        "frame_index": index,
        "source_video_frame_index": source_frame,
        "output_time_ms": 1000 * index / fps,
        "timestamp_ms": float(time),
        "world_to_camera": view.tolist(),
        "intrinsics": intrinsics.tolist(),
        "current_gaze": {
            "sample_index": index,
            "fixation_id": active_fixation,
            **projection(index),
        },
        "raw_trail": [
            {"sample_index": sample, **projection(sample)}
            for sample in range(raw_start, index + 1)
        ],
        "fixation_scanpath": [
            {"fixation_id": number, **projection(anchor)}
            for number, _, _, _, anchor, _ in completed
        ],
    }


def draw_path(cv, raw, scan, pixels, visible, times, raw_start, completed, index, args):
    line = cv.LINE_AA
    previous = None
    for sample in range(raw_start, index + 1):
        if not visible[sample]:
            previous = None
            continue
        point = tuple(pixels[sample])
        if previous is not None and 0 < times[sample] - times[sample - 1] <= args.max_gap_ms:
            cv.line(raw, previous, point, (0, 180, 255), 2, line)
        cv.circle(raw, point, 2 if sample != index else 5, (0, 230, 255), -1, line)
        previous = point

    previous, previous_group = None, None
    labels = []
    for number, group, _, _, anchor, duration in completed:
        if anchor is None or not visible[anchor]:
            previous = None
            continue
        point = tuple(pixels[anchor])
        if previous is not None and group == previous_group:
            cv.line(scan, previous, point, (255, 190, 50), 2, line)
        previous, previous_group = point, group
        radius = max(1, round(math.sqrt(duration * args.circle_area_per_ms / math.pi)))
        labels.append((point, radius, str(number)))
    for point, radius, number in labels:
        cv.circle(scan, point, radius, (255, 190, 50), 2, line)
        size, _ = cv.getTextSize(number, cv.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        position = (point[0] - size[0] // 2, point[1] + size[1] // 2)
        draw_text(cv, scan, number, position, 0.45)


def draw_text(cv, frame, text, position, scale):
    cv.putText(frame, text, position, cv.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv.LINE_AA)
    cv.putText(frame, text, position, cv.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv.LINE_AA)


def render_views(args):
    import cv2 as cv

    rows, times, origins, directions, sample_count = load_eye(args.trace, args.eye, args.limit)
    capture = None
    writers = []
    try:
        width, height, fps = args.width, args.height, args.fps
        video_frames = range(sample_count)
        if args.video:
            capture = cv.VideoCapture(str(args.video))
            if not capture.isOpened():
                raise ValueError(f"Impossibile aprire il video {args.video}")
            width = int(capture.get(cv.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv.CAP_PROP_FPS)
            frame_count = int(capture.get(cv.CAP_PROP_FRAME_COUNT))
            skipped = set(args.skip_video_frame)
            if any(index >= frame_count for index in skipped) or frame_count - len(skipped) != sample_count:
                raise ValueError(
                    f"Il video ha {frame_count} frame per {sample_count} campioni. "
                    "Indica gli indici verificati dei fotogrammi extra con --skip-video-frame."
                )
            video_frames = [i for i in range(frame_count) if i not in skipped]
        if min(width, height, fps) <= 0 or not math.isfinite(fps):
            raise ValueError("Dimensioni o frequenza video non valide.")

        # MP4V in OpenCV truncates odd dimensions. Crop output only after
        # projecting in the input image's full coordinate system.
        output_size = (width - width % 2, height - height % 2)
        if min(output_size) < 2:
            raise ValueError("La risoluzione di output deve essere almeno 2 × 2.")
        views, intrinsics = (np.stack(group) for group in zip(*[
            replay_camera(row, width, height, args.replay_width, args.replay_height, following)
            for row, following in rows
        ]))
        scene = GaussianScene(args.model, args.white_background)
        points = scene.anchors(origins, directions, intrinsics[:, 1, 1], args.alpha_min, args.batch_size)
        if not np.isfinite(points).any():
            raise ValueError("Nessuna superficie 3D visibile lungo i raggi selezionati.")
        events = fixation_events(
            directions, times, points, args.velocity_threshold, args.minimum_ms, args.max_gap_ms,
        )
        for file in ("raw_gaze_trajectory.mp4", "fixation_scanpath.mp4"):
            writer = cv.VideoWriter(str(args.output_dir / file), cv.VideoWriter_fourcc(*"mp4v"),
                                    fps, output_size)
            writers.append(writer)
            if not writer.isOpened():
                raise RuntimeError(f"Impossibile creare {file}")

        active_fixations = [None] * len(times)
        for number, _, start, end, _, _ in events:
            active_fixations[start:end + 1] = [number] * (end - start + 1)
        cursor = completed_count = 0
        with (args.output_dir / "gaze_visibility.json").open("w", encoding="utf-8") as file:
            write_visibility_header(file, args, (width, height), output_size, fps,
                                    times, origins, directions, points, events)
            for index, (view, camera, time) in enumerate(zip(views, intrinsics, times)):
                image, alpha = scene.render(view[None], camera[None], width, height, rgb=capture is None)
                image, alpha = image[0].cpu().numpy(), alpha[0, :, :, 0].cpu().numpy()
                source_frame = None
                if capture is None:
                    rgb = (image[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
                    frame = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
                else:
                    source_frame = video_frames[index]
                    while cursor <= source_frame:
                        ok, frame = capture.read()
                        if not ok:
                            raise RuntimeError(f"Lettura video interrotta al frame {cursor}.")
                        cursor += 1
                raw, scan = frame.copy(), frame.copy()
                pixels, states = project(points[:index + 1], view, camera, image[:, :, -1], alpha,
                                         output_size, args.alpha_min, args.occlusion_tolerance)
                states[~np.isfinite(directions[:index + 1]).all(axis=1)] = "no_gaze"
                raw_start = int(np.searchsorted(times, time - args.trail_ms))
                while completed_count < len(events) and events[completed_count][3] <= index:
                    completed_count += 1
                completed = events[:completed_count]
                draw_path(cv, raw, scan, pixels, states == "visible", times, raw_start,
                          completed, index, args)
                for writer, result in zip(writers, (raw, scan)):
                    writer.write(result[:output_size[1], :output_size[0]])
                if index:
                    file.write(",\n")
                json.dump(frame_visibility(index, source_frame, time, fps, view, camera,
                                           pixels, states, raw_start, completed, active_fixations[index]),
                          file, allow_nan=False, separators=(",", ":"))
                if (index + 1) % 100 == 0:
                    print(f"{index + 1}/{len(times)} fotogrammi", flush=True)
            file.write("\n]}\n")

        with (args.output_dir / "events.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("number", "source", "onset_ms", "offset_ms", "duration_ms",
                             "anchor_sample", "anchor_x", "anchor_y", "anchor_z"))
            for number, _, start, end, anchor, duration in events:
                position = points[anchor] if anchor is not None else ("", "", "")
                writer.writerow((number, "gaze", times[start], times[end], duration, anchor, *position))
    finally:
        for writer in writers:
            writer.release()
        if capture is not None:
            capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path, help="File point_cloud.ply del modello 3DGS")
    parser.add_argument("--eye", required=True, type=int, choices=(0, 1))
    parser.add_argument("--output-dir", required=True, type=Path, help="Nuova cartella di output")
    parser.add_argument("--video", type=Path, help="MP4 pulito dello stesso occhio e sessione")
    parser.add_argument("--skip-video-frame", action="append", type=int, default=[],
                        help="Indice da zero di un frame extra verificato. Ripetibile.")
    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=788)
    parser.add_argument("--replay-width", type=int, default=1200)
    parser.add_argument("--replay-height", type=int, default=789)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--limit", type=int, help="Elabora solo i primi N campioni")
    parser.add_argument("--trail-ms", type=float, default=1000)
    parser.add_argument("--max-gap-ms", type=float, default=100)
    parser.add_argument("--velocity-threshold", type=float, default=20)
    parser.add_argument("--minimum-ms", type=float, default=100)
    parser.add_argument("--alpha-min", type=float, default=0.5)
    parser.add_argument("--occlusion-tolerance", type=float, default=0.05, help="In unità del modello")
    parser.add_argument("--circle-area-per-ms", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    positive = (args.width, args.height, args.replay_width, args.replay_height, args.fps,
                args.batch_size, args.trail_ms, args.max_gap_ms, args.velocity_threshold,
                args.minimum_ms, args.circle_area_per_ms)
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        parser.error("Dimensioni, frequenza, tempi e soglie devono essere positivi e finiti.")
    if (not 0 < args.alpha_min <= 1 or not math.isfinite(args.occlusion_tolerance)
            or args.occlusion_tolerance < 0 or (args.limit is not None and args.limit < 1)):
        parser.error("Valori non validi per --alpha-min, --occlusion-tolerance o --limit.")
    if args.skip_video_frame and (not args.video or min(args.skip_video_frame) < 0):
        parser.error("--skip-video-frame richiede --video e indici non negativi.")

    destination = args.output_dir.resolve()
    config = vars(args).copy()
    try:
        if destination.exists():
            raise FileExistsError(f"La cartella di output esiste già: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            args.output_dir = Path(temp) / "views"
            args.output_dir.mkdir()
            render_views(args)
            (args.output_dir / "config.json").write_text(
                json.dumps(config, default=str, indent=2) + "\n", encoding="utf-8",
            )
            args.output_dir.rename(destination)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Errore: {error}", file=sys.stderr)
        return 2
    print(f"Viste esportate in {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
