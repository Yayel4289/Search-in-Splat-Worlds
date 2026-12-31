"""Reproject gaze surface points into X-AnyLabeling photos or renders."""

import json
import math
import os
import struct
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from gaze_views.gaze_scene import GaussianScene
from gaze_views.prepare_gaze_rays import TRACE_TO_MODEL_AXES, quaternion_matrix


CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8)}


def frame_key(name):
    return Path(name.replace("\\", "/")).stem.casefold()


def unpack(file, fmt):
    fmt = "<" + fmt
    data = file.read(struct.calcsize(fmt))
    if len(data) != struct.calcsize(fmt):
        raise ValueError(f"Truncated COLMAP file: {file.name}")
    return struct.unpack(fmt, data)


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple

    def pixels(self, xyz):
        x, y = xyz[:2] / xyz[2]
        k1, k2, p1, p2 = self.distortion
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        dx = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return self.fx * dx + self.cx, self.fy * dy + self.cy

    def contains(self, uv):
        u, v = uv
        return 0 <= u < self.width and 0 <= v < self.height

    def matrix(self):
        return np.array(((self.fx, 0, self.cx), (0, self.fy, self.cy), (0, 0, 1)))


def read_colmap(directory):
    intrinsics = {}
    with (directory / "cameras.bin").open("rb") as file:
        count, = unpack(file, "Q")
        for _ in range(count):
            camera_id, model_id, width, height = unpack(file, "iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model {model_id} in {directory}")
            name, size = CAMERA_MODELS[model_id]
            params = unpack(file, "d" * size)
            if name in ("PINHOLE", "OPENCV"):
                fx, fy, cx, cy, *distortion = params
            else:
                fx, cx, cy, *distortion = params
                fy = fx
            if not width or not height or min(fx, fy) <= 0 or not all(map(math.isfinite, params)):
                raise ValueError(f"Invalid intrinsics for COLMAP camera {camera_id}")
            intrinsics[camera_id] = Intrinsics(width, height, fx, fy, cx, cy,
                                               tuple((distortion + [0] * 4)[:4]))

    images = {}
    image_path = directory / "images.bin"
    file_size = image_path.stat().st_size
    with image_path.open("rb") as file:
        count, = unpack(file, "Q")
        for _ in range(count):
            _, qw, qx, qy, qz, tx, ty, tz, camera_id = unpack(file, "i7di")
            name = bytearray()
            while (char := file.read(1)) != b"\0":
                if not char:
                    raise ValueError(f"Unterminated image name in {file.name}")
                name.extend(char)
            key = frame_key(name.decode("utf-8"))
            if key in images:
                raise ValueError(f"Duplicate image stem in COLMAP: {key}")
            rotation = np.array(quaternion_matrix(qx, qy, qz, qw))
            center = -rotation.T @ np.array((tx, ty, tz))
            images[key] = (intrinsics[camera_id], center, rotation)
            points, = unpack(file, "Q")
            file.seek(24 * points, 1)
            if file.tell() > file_size:
                raise ValueError(f"Truncated point observations in {file.name}")
    return images


@dataclass
class View:
    annotation: Intrinsics
    rectified: Intrinsics
    center: np.ndarray
    rotation: np.ndarray
    boxes: dict
    target_not_visible: bool

    def camera_point(self, point):
        return self.rotation @ (point - self.center)

    def view_matrix(self):
        matrix = np.eye(4)
        matrix[:3, :3] = self.rotation
        matrix[:3, 3] = -self.rotation @ self.center
        return matrix


def read_labels(label, path, intrinsics):
    if (label["imageWidth"], label["imageHeight"]) != (intrinsics.width, intrinsics.height):
        raise ValueError(f"{path}: annotation dimensions differ from the mapped camera image "
                         f"({intrinsics.width}x{intrinsics.height})")
    boxes = {}
    for shape in label["shapes"]:
        if shape.get("shape_type") != "rectangle":
            continue
        points = np.asarray(shape["points"], dtype=float)
        if points.shape not in ((2, 2), (4, 2)) or not np.isfinite(points).all():
            raise ValueError(f"{path}: invalid rectangle points")
        lower, upper = points.min(axis=0), points.max(axis=0)
        if ((lower < 0).any() or (upper > (intrinsics.width, intrinsics.height)).any()
                or (lower >= upper).any()):
            raise ValueError(f"{path}: rectangle is empty or outside the image")
        name = shape["label"]
        if not name or name in ("background", "other"):
            raise ValueError(f"{path}: invalid rectangle label {name!r}")
        boxes.setdefault(name, []).append((*lower, *upper))
    return boxes, (label.get("flags") or {}).get("target_not_visible") is True


def load_views(directory, cameras_file, raw_directory, rectified_directory, render_camera_map=None):
    if render_camera_map is None and raw_directory is None:
        raise ValueError("Photo annotations require colmap_raw. Numbered renders require render_camera_map.")
    raw = read_colmap(raw_directory) if render_camera_map is None else None
    rectified = read_colmap(rectified_directory)
    render_keys = None
    if render_camera_map is not None:
        render_keys = {frame_key(image): frame_key(camera) for image, camera in render_camera_map.items()}
        if (not render_keys or len(render_keys) != len(render_camera_map)
                or len(set(render_keys.values())) != len(render_keys)):
            raise ValueError("render_camera_map must map each distinct render to a distinct camera")
    cameras = {}
    for entry in json.loads(cameras_file.read_text(encoding="utf-8-sig")):
        key = frame_key(entry["img_name"])
        if key in cameras:
            raise ValueError(f"Duplicate image stem in cameras.json: {key}")
        cameras[key] = entry

    views = {}
    for path in sorted(directory.glob("*.json")):
        label = json.loads(path.read_text(encoding="utf-8-sig"))
        if "imagePath" not in label:
            raise ValueError(f"{path}: expected a native X-AnyLabeling annotation with imagePath")
        image_key = frame_key(label["imagePath"])
        if render_keys is not None and image_key not in render_keys:
            raise ValueError(f"{path}: no verified camera mapping for {label['imagePath']}")
        key = render_keys[image_key] if render_keys is not None else image_key
        if key in views:
            raise ValueError(f"Duplicate X-AnyLabeling annotation for camera: {key}")
        if key not in cameras or key not in rectified or (raw is not None and key not in raw):
            raise ValueError(f"{path}: image not present in the scene camera files")
        entry = cameras[key]
        center = np.array(entry["position"])
        rotation = np.array(entry["rotation"]).T
        undistorted, rect_center, rect_rotation = rectified[key]
        annotation, ann_center, ann_rotation = raw[key] if raw is not None else rectified[key]
        if ((entry["width"], entry["height"]) != (undistorted.width, undistorted.height)
                or any(undistorted.distortion)
                or not all(np.allclose(a, b, atol=1e-5, rtol=1e-6) for a, b in (
                    (center, ann_center), (center, rect_center),
                    (rotation, ann_rotation), (rotation, rect_rotation),
                    ((entry["fx"], entry["fy"]), (undistorted.fx, undistorted.fy)),
                ))):
            raise ValueError(f"{key}: 3DGS camera does not match the COLMAP calibration")
        if render_keys is not None and not np.allclose(
            (undistorted.cx, undistorted.cy), (undistorted.width / 2, undistorted.height / 2),
            atol=1e-5, rtol=0,
        ):
            raise ValueError(f"{key}: numbered 3DGS renders require centered pinhole intrinsics")
        boxes, absent = read_labels(label, path, annotation)
        views[key] = View(annotation, undistorted, center, rotation, boxes, absent)
    if not views:
        raise ValueError(f"No X-AnyLabeling JSON annotations in {directory}")
    return views


def in_box(pixel, box, margin):
    u, v = pixel
    left, top, right, bottom = box
    return left - margin <= u < right + margin and top - margin <= v < bottom + margin


class ImageAOI:
    def __init__(self, specification, base, annotation_dir, settings):
        self.settings = settings
        self.target = specification.get("target")
        self.complete = specification.get("aois_complete", False)
        self.frame = specification.get("trace_frame", "model_y_invert")
        if self.frame not in ("model_y_invert", "model"):
            raise ValueError("trace_frame must be model_y_invert or model")
        self.axes = np.array(TRACE_TO_MODEL_AXES if self.frame == "model_y_invert" else (1, 1, 1))
        data_root = specification.get("data_root", ".")
        base = base / os.path.expandvars(data_root)
        if not base.is_dir():
            raise FileNotFoundError(f"Scene data root not found: {base}. Check data_root and its environment variable.")
        self.model = (base / specification["model"]).resolve()
        if not self.model.is_file():
            raise FileNotFoundError(f"Scene PLY not found: {self.model}")
        self.views = load_views(
            annotation_dir / specification.get("annotation_subdir", ""),
            base / specification["cameras"],
            base / specification["colmap_raw"] if "colmap_raw" in specification else None,
            base / specification["colmap_undistorted"], specification.get("render_camera_map"),
        )
        self._scene = None
        self.depth_view = lru_cache(maxsize=24)(self.render_depth_view)

    def geometry(self):
        if self._scene is None:
            try:
                self._scene = GaussianScene(self.model, white_background=False)
            except ImportError as error:
                raise RuntimeError("Install CUDA-enabled PyTorch and the metrics requirements "
                                   "to estimate gaze depth with gsplat.") from error
        return self._scene

    def release_geometry(self):
        self._scene = None

    def render_depth_view(self, key):
        view = self.views[key]
        camera = view.rectified
        depth, alpha = self.geometry().render(view.view_matrix()[None], camera.matrix()[None],
                                              camera.width, camera.height)
        return depth[0, :, :, 0].cpu().numpy(), alpha[0, :, :, 0].cpu().numpy()

    def has_target(self, target):
        return any(target in view.boxes for view in self.views.values())

    def classify_rays(self, rays, target, present):
        if not rays:
            return []
        if present and not self.has_target(target):
            return [(None, "missing_target_annotation")] * len(rays)
        if not present and self.has_target(target):
            raise ValueError(f"Target-absent scene contains a rectangle labelled {target}")
        origins, directions = (np.asarray(items) * self.axes for items in zip(*rays))
        focal = np.full(len(rays), np.median([view.rectified.fy for view in self.views.values()]))
        points = self.geometry().anchors(origins, directions, focal,
                                         self.settings["min_depth_alpha"], batch_size=8)
        return [self.classify_point(point, direction, target, present)
                for point, direction in zip(points, directions)]

    def classify_point(self, point, direction, target, present):
        if not np.isfinite(point).all():
            return None, "no_gaze_depth"
        candidates = []
        for key, view in self.views.items():
            target_boxes = view.boxes.get(target, ())
            if present and not target_boxes and not view.target_not_visible:
                continue
            if present and target_boxes and view.target_not_visible:
                raise ValueError(f"{key}: {target} is annotated and marked target_not_visible")
            if not present and not view.boxes and not view.target_not_visible:
                continue
            xyz = view.camera_point(point)
            if xyz[2] <= 0:
                continue
            annotation_pixel, rect_pixel = view.annotation.pixels(xyz), view.rectified.pixels(xyz)
            if not view.annotation.contains(annotation_pixel) or not view.rectified.contains(rect_pixel):
                continue
            angle_score = float(np.dot(point - view.center, direction) / np.linalg.norm(point - view.center))
            candidates.append((-angle_score, key, xyz[2], annotation_pixel, rect_pixel))

        votes = []
        margin = self.settings["margin_px"]
        for _, key, z, pixel, undistorted in sorted(candidates):
            u, v = map(int, undistorted)
            depth, alpha = self.depth_view(key)
            surface = depth[v, u]
            if (not alpha[v, u] >= self.settings["min_depth_alpha"] or not np.isfinite(surface)
                    or surface <= 0 or abs(surface - z) > self.settings["depth_rel_tolerance"] * z):
                continue
            boxes = self.views[key].boxes
            if any(in_box(pixel, box, margin) for box in boxes.get(target, ())):
                votes.append(target)
            elif self.complete:
                overlap = [(float((box[2] - box[0]) * (box[3] - box[1])), name)
                           for name, rectangles in boxes.items() for box in rectangles
                           if in_box(pixel, box, margin)]
                votes.append(min(overlap)[1] if overlap else "background")
            else:
                votes.append("background")
            if len(votes) == 3:
                break

        if len(votes) < 2:
            return None, "insufficient_visible_views"
        winner, count = Counter(votes).most_common(1)[0]
        if count >= 2:
            return winner, "classified"
        if sum(vote != target for vote in votes) >= 2:
            return "other", "classified"
        return None, "view_disagreement"
