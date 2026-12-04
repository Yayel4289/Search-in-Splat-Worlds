"""Depth and RGB rendering of an original 3DGS checkpoint with gsplat."""

import math

import numpy as np

from prepare_gaze_rays import quaternion_matrix, vector


TRACE_TO_MODEL = np.diag([1.0, -1.0, -1.0])
OPENGL_TO_OPENCV = TRACE_TO_MODEL


def world_to_camera(rotation, center):
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ center
    return view


def replay_camera(row, width, height, replay_width, replay_height, following=None):
    """Reconstruct the stereo desktop camera used by the local EyeNavGS fork."""
    quat = np.array(vector(row, "Quaternion", "XYZW"))
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Quaternione della camera non valido.")
    quat /= norm
    rotation = np.asarray(quaternion_matrix(*quat))
    center = TRACE_TO_MODEL @ vector(row, "Position", "XYZ")
    rotation = OPENGL_TO_OPENCV @ rotation.T @ TRACE_TO_MODEL.T
    left, right, down, up = vector(row, "FOV", "1234")
    # Camera::interpolate at t=0 keeps the first pose and principal point,
    # but the fork's fovy blend selects the following camera.
    focal_row = following if following is not None else row
    fovy = float(focal_row["FOV4"]) - float(focal_row["FOV3"])
    vertical_scale = 1 / math.tan(fovy / 2)
    fx = width * vertical_scale / (2 * replay_width / replay_height)
    fy = height * vertical_scale / 2
    tan_left, tan_right, tan_down, tan_up = np.tan(np.abs([left, right, down, up]))
    cx = width * tan_left / (tan_left + tan_right)
    cy = height * tan_up / (tan_down + tan_up)
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return world_to_camera(rotation, center), intrinsics


def gaze_camera(origin, direction):
    up = np.eye(3)[np.argmin(np.abs(direction))]
    right = np.cross(direction, up)
    right /= np.linalg.norm(right)
    down = np.cross(direction, right)
    return world_to_camera(np.stack((right, down, direction)), origin)


class GaussianScene:
    def __init__(self, path, white_background):
        import torch
        from gsplat import rasterization
        from plyfile import PlyData

        if not torch.cuda.is_available():
            raise RuntimeError("gsplat richiede PyTorch con CUDA e una GPU NVIDIA disponibile.")
        self.torch = torch
        self.rasterization = rasterization
        vertices = PlyData.read(str(path))["vertex"].data
        names = vertices.dtype.names

        def columns(keys):
            return self.tensor(np.column_stack([vertices[key] for key in keys]))

        self.means = columns(("x", "y", "z"))
        self.quats = torch.nn.functional.normalize(columns([f"rot_{i}" for i in range(4)]), dim=-1)
        self.scales = columns([f"scale_{i}" for i in range(3)]).exp()
        self.opacities = self.tensor(vertices["opacity"].copy()).sigmoid()
        dc = columns([f"f_dc_{i}" for i in range(3)])[:, None, :]
        rest_names = sorted((name for name in names if name.startswith("f_rest_")),
                            key=lambda name: int(name.rsplit("_", 1)[1]))
        if rest_names:
            rest = columns(rest_names).reshape(len(vertices), 3, -1).transpose(1, 2)
            dc = torch.cat((dc, rest), dim=1)
        self.sh_degree = math.isqrt(dc.shape[1]) - 1
        if (self.sh_degree + 1) ** 2 != dc.shape[1] or self.sh_degree > 4:
            raise ValueError("Coefficienti armonici del PLY non supportati.")
        self.sh = dc.contiguous()
        self.depth_colors = torch.zeros_like(self.means[:, :1]).contiguous()
        self.background = self.tensor([[float(white_background)] * 3])

    def tensor(self, values):
        return self.torch.as_tensor(values, dtype=self.torch.float32, device="cuda")

    def render(self, views, intrinsics, width, height, rgb=False):
        with self.torch.inference_mode():
            values, alpha, _ = self.rasterization(
                self.means, self.quats, self.scales, self.opacities,
                self.sh if rgb else self.depth_colors,
                self.tensor(views), self.tensor(intrinsics), width, height,
                render_mode="RGB+ED" if rgb else "ED",
                sh_degree=self.sh_degree if rgb else None,
                backgrounds=self.background if rgb else None,
                near_plane=0.01, far_plane=1000.0,
            )
        return values, alpha

    def anchors(self, origins, directions, focal, alpha_min, batch_size):
        points = np.full_like(origins, np.nan)
        indices = np.flatnonzero(np.isfinite(directions).all(axis=1))
        # gsplat samples pixel (8, 8) at its center, (8.5, 8.5).
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start + batch_size]
            views = np.stack([gaze_camera(origins[i], directions[i]) for i in batch])
            cameras = np.repeat(np.eye(3, dtype=np.float32)[None], len(batch), axis=0)
            cameras[:, 0, 0] = cameras[:, 1, 1] = focal[batch]
            cameras[:, :2, 2] = 8.5
            depth, alpha = self.render(views, cameras, 16, 16)
            depth = depth[:, 8, 8, 0].cpu().numpy()
            alpha = alpha[:, 8, 8, 0].cpu().numpy()
            valid = (alpha >= alpha_min) & np.isfinite(depth) & (depth > 0)
            selected = batch[valid]
            points[selected] = origins[selected] + directions[selected] * depth[valid, None]
        return points
