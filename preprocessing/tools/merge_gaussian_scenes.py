#!/usr/bin/env python3
"""Merge two 3DGS PLY files by transforming object Gaussians into a main scene.

The default placement is automatic but deliberately simple:
build robust PCA bounding boxes for the main scene and object, create a target
box inside the main scene, solve the corresponding 8-corner similarity transform
with Umeyama, then apply it to object Gaussian centers, scales, and rotations.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from plyfile import PlyData, PlyElement


REPO_ROOT = Path(__file__).resolve().parents[1]
GS_ROOT = REPO_ROOT / "gaussian-splatting"
COLMAP_LOADER_PATH = GS_ROOT / "scene" / "colmap_loader.py"
_COLMAP_SPEC = importlib.util.spec_from_file_location("gs_colmap_loader", COLMAP_LOADER_PATH)
if _COLMAP_SPEC is None or _COLMAP_SPEC.loader is None:
    raise ImportError(f"Could not load {COLMAP_LOADER_PATH}")
_COLMAP_LOADER = importlib.util.module_from_spec(_COLMAP_SPEC)
_COLMAP_SPEC.loader.exec_module(_COLMAP_LOADER)
qvec2rotmat = _COLMAP_LOADER.qvec2rotmat
read_extrinsics_binary = _COLMAP_LOADER.read_extrinsics_binary
read_extrinsics_text = _COLMAP_LOADER.read_extrinsics_text
read_intrinsics_binary = _COLMAP_LOADER.read_intrinsics_binary
read_intrinsics_text = _COLMAP_LOADER.read_intrinsics_text


def load_ply(path: Path) -> PlyData:
    if not path.exists():
        raise FileNotFoundError(path)
    return PlyData.read(path)


def vertex_xyz(vertex: np.ndarray) -> np.ndarray:
    return np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1).astype(np.float64)


def parse_pair(value: str) -> Tuple[float, float]:
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated floats")
    return float(parts[0]), float(parts[1])


def read_colmap_model(sparse_dir: Path):
    images_bin = sparse_dir / "images.bin"
    cameras_bin = sparse_dir / "cameras.bin"
    if images_bin.exists() and cameras_bin.exists():
        return read_extrinsics_binary(images_bin), read_intrinsics_binary(cameras_bin)

    images_txt = sparse_dir / "images.txt"
    cameras_txt = sparse_dir / "cameras.txt"
    if images_txt.exists() and cameras_txt.exists():
        return read_extrinsics_text(images_txt), read_intrinsics_text(cameras_txt)

    raise FileNotFoundError(f"Could not find COLMAP images/cameras files in {sparse_dir}")


def camera_params(camera) -> Tuple[float, float, float, float]:
    model = camera.model.upper()
    params = tuple(float(v) for v in camera.params)
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params[:3]
        return f, f, cx, cy
    if model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
        return fx, fy, cx, cy
    raise ValueError(f"Camera ray placement currently supports PINHOLE/SIMPLE_PINHOLE, got {camera.model}")


def project_points_pinhole(xyz: np.ndarray, image, camera) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rot = qvec2rotmat(image.qvec)
    trans = np.asarray(image.tvec, dtype=np.float64)
    cam_xyz = xyz @ rot.T + trans[None, :]
    depth = cam_xyz[:, 2]
    in_front = depth > 1e-8
    z = np.where(in_front, depth, 1.0)
    fx, fy, cx, cy = camera_params(camera)
    uv = np.stack([fx * cam_xyz[:, 0] / z + cx, fy * cam_xyz[:, 1] / z + cy], axis=1)
    return uv, depth, in_front


def unproject_pinhole(uv: np.ndarray, depth: float, image, camera) -> np.ndarray:
    fx, fy, cx, cy = camera_params(camera)
    cam_point = np.array(
        [
            (uv[0] - cx) * depth / fx,
            (uv[1] - cy) * depth / fy,
            depth,
        ],
        dtype=np.float64,
    )
    rot = qvec2rotmat(image.qvec)
    trans = np.asarray(image.tvec, dtype=np.float64)
    return rot.T @ (cam_point - trans)


def robust_pca_box(
    xyz: np.ndarray,
    q_low: float,
    q_high: float,
    sample_size: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    axis_lo = np.quantile(xyz, q_low, axis=0)
    axis_hi = np.quantile(xyz, q_high, axis=0)
    mask = np.all((xyz >= axis_lo) & (xyz <= axis_hi), axis=1)
    subset = xyz[mask]
    if subset.shape[0] < 16:
        subset = xyz

    if subset.shape[0] > sample_size:
        rng = np.random.default_rng(seed)
        subset = subset[rng.choice(subset.shape[0], size=sample_size, replace=False)]

    origin = subset.mean(axis=0)
    centered = subset - origin
    cov = centered.T @ centered / max(centered.shape[0], 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    axes = eigvecs[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1.0

    local = (subset - origin) @ axes
    local_lo = np.quantile(local, q_low, axis=0)
    local_hi = np.quantile(local, q_high, axis=0)
    dims = local_hi - local_lo
    center_local = (local_lo + local_hi) * 0.5
    center_world = origin + center_local @ axes.T

    return {
        "origin": origin,
        "axes": axes,
        "local_lo": local_lo,
        "local_hi": local_hi,
        "dims": dims,
        "center_world": center_world,
        "axis_lo": axis_lo,
        "axis_hi": axis_hi,
        "num_points_used": np.array([subset.shape[0]], dtype=np.int64),
    }


def robust_axis_box(xyz: np.ndarray, q_low: float, q_high: float) -> Dict[str, np.ndarray]:
    axis_lo = np.quantile(xyz, q_low, axis=0)
    axis_hi = np.quantile(xyz, q_high, axis=0)
    dims = axis_hi - axis_lo
    center_world = (axis_lo + axis_hi) * 0.5
    return {
        "origin": np.zeros(3, dtype=np.float64),
        "axes": np.eye(3, dtype=np.float64),
        "local_lo": axis_lo,
        "local_hi": axis_hi,
        "dims": dims,
        "center_world": center_world,
    }


def box_corners(origin: np.ndarray, axes: np.ndarray, local_lo: np.ndarray, local_hi: np.ndarray) -> np.ndarray:
    corners = []
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                local = np.array(
                    [
                        local_hi[0] if i else local_lo[0],
                        local_hi[1] if j else local_lo[1],
                        local_hi[2] if k else local_lo[2],
                    ],
                    dtype=np.float64,
                )
                corners.append(origin + local @ axes.T)
    return np.asarray(corners, dtype=np.float64)


def bbox_summary(xyz: np.ndarray) -> dict:
    lo = xyz.min(axis=0)
    hi = xyz.max(axis=0)
    q01 = np.quantile(xyz, 0.01, axis=0)
    q99 = np.quantile(xyz, 0.99, axis=0)
    return {
        "min": lo,
        "max": hi,
        "center": (lo + hi) * 0.5,
        "dims": hi - lo,
        "q01": q01,
        "q99": q99,
        "robust_center_q01_q99": (q01 + q99) * 0.5,
        "robust_dims_q01_q99": q99 - q01,
        "sim_area": np.array([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], dtype=np.float64),
    }


def oriented_box_summary(
    origin: np.ndarray,
    axes: np.ndarray,
    local_lo: np.ndarray,
    local_hi: np.ndarray,
) -> dict:
    corners = box_corners(origin, axes, local_lo, local_hi)
    return {
        "origin": origin,
        "axes_columns": axes,
        "local_lo": local_lo,
        "local_hi": local_hi,
        "local_dims": local_hi - local_lo,
        "corners_world": corners,
    }


def umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Return s, R, t mapping row-vector src to dst via dst = s * src @ R.T + t."""

    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 3:
        raise ValueError("src and dst must both be N x 3 arrays")
    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_centered = src - src_mean
    dst_centered = dst - dst_mean

    cov = dst_centered.T @ src_centered / n
    u, singular_values, vt = np.linalg.svd(cov)
    sign = np.ones(3)
    if np.linalg.det(u @ vt) < 0:
        sign[-1] = -1.0
    r = u @ np.diag(sign) @ vt
    var_src = np.sum(src_centered * src_centered) / n
    scale = float(np.sum(singular_values * sign) / max(var_src, 1e-12))
    t = dst_mean - scale * (r @ src_mean)
    return scale, r, t


def matrix_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    trace = np.trace(r)
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    else:
        idx = int(np.argmax(np.diag(r)))
        if idx == 0:
            s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif idx == 1:
            s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_multiply_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    out = np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def rotation_about_axis(axis: str, degrees: float) -> np.ndarray:
    theta = math.radians(degrees)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    if axis == "x":
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cos_t, -sin_t],
                [0.0, sin_t, cos_t],
            ],
            dtype=np.float64,
        )
    if axis == "y":
        return np.array(
            [
                [cos_t, 0.0, sin_t],
                [0.0, 1.0, 0.0],
                [-sin_t, 0.0, cos_t],
            ],
            dtype=np.float64,
        )
    if axis == "z":
        return np.array(
            [
                [cos_t, -sin_t, 0.0],
                [sin_t, cos_t, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    raise ValueError(f"Unknown stack axis {axis}")


def apply_local_yaw(axes: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate a target basis around its local z/up axis."""

    if abs(yaw_deg) < 1e-12:
        return axes
    return axes @ rotation_about_axis("z", yaw_deg)


def transform_object_vertex(vertex: np.ndarray, scale: float, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = vertex.copy()
    xyz = vertex_xyz(out)
    xyz_new = scale * (xyz @ rotation.T) + translation[None, :]
    out["x"] = xyz_new[:, 0].astype(out["x"].dtype)
    out["y"] = xyz_new[:, 1].astype(out["y"].dtype)
    out["z"] = xyz_new[:, 2].astype(out["z"].dtype)

    for name in ("scale_0", "scale_1", "scale_2"):
        if name in out.dtype.names:
            out[name] = (out[name].astype(np.float64) + math.log(scale)).astype(out[name].dtype)

    rot_names = [f"rot_{i}" for i in range(4)]
    if all(name in out.dtype.names for name in rot_names):
        q_old = np.stack([out[name] for name in rot_names], axis=1).astype(np.float64)
        q_old /= np.linalg.norm(q_old, axis=1, keepdims=True)
        q_delta = matrix_to_quat_wxyz(rotation)
        q_delta = np.broadcast_to(q_delta[None, :], q_old.shape)
        q_new = quat_multiply_wxyz(q_delta, q_old)
        for idx, name in enumerate(rot_names):
            out[name] = q_new[:, idx].astype(out[name].dtype)

    normal_names = ("nx", "ny", "nz")
    if all(name in out.dtype.names for name in normal_names):
        normals = np.stack([out[name] for name in normal_names], axis=1).astype(np.float64)
        normals_new = normals @ rotation.T
        for idx, name in enumerate(normal_names):
            out[name] = normals_new[:, idx].astype(out[name].dtype)

    return out


def compatible_vertex_copy(src: np.ndarray, dst_dtype: np.dtype) -> np.ndarray:
    src_names = set(src.dtype.names or ())
    dst_names = set(dst_dtype.names or ())
    if src_names != dst_names:
        missing = sorted(dst_names - src_names)
        extra = sorted(src_names - dst_names)
        raise ValueError(f"PLY vertex properties differ. Missing in object: {missing}; extra in object: {extra}")

    out = np.empty(src.shape, dtype=dst_dtype)
    for name in dst_dtype.names:
        out[name] = src[name].astype(dst_dtype[name], copy=False)
    return out


def make_target_box(
    main_box: Dict[str, np.ndarray],
    object_box: Dict[str, np.ndarray],
    scale: float,
    target_fracs: Tuple[float, float],
    ground_offset_frac: float,
) -> Tuple[np.ndarray, np.ndarray]:
    main_lo = main_box["local_lo"]
    main_dims = main_box["dims"]
    object_dims = object_box["dims"]
    target_dims = object_dims * scale

    center_local = main_lo + 0.5 * main_dims
    center_local[0] = main_lo[0] + target_fracs[0] * main_dims[0]
    center_local[1] = main_lo[1] + target_fracs[1] * main_dims[1]
    center_local[2] = main_lo[2] + ground_offset_frac * main_dims[2] + 0.5 * target_dims[2]

    target_lo = center_local - 0.5 * target_dims
    target_hi = center_local + 0.5 * target_dims
    return target_lo, target_hi


def make_camera_ray_target(
    main_xyz: np.ndarray,
    main_source: Path,
    object_box: Dict[str, np.ndarray],
    scale: float,
    view_name: str | None,
    target_uv: Tuple[float, float],
    depth_window_frac: float,
    depth_quantile: float,
    yaw_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    images, cameras = read_colmap_model(main_source / "sparse" / "0")
    sorted_images = sorted(images.values(), key=lambda im: im.name)
    if view_name is None:
        image = sorted_images[0]
    else:
        matches = [im for im in sorted_images if im.name == view_name or Path(im.name).stem == Path(view_name).stem]
        if not matches:
            raise ValueError(f"Could not find view {view_name} in {main_source / 'sparse' / '0'}")
        image = matches[0]

    camera = cameras[image.camera_id]
    target_px = np.array([target_uv[0] * camera.width, target_uv[1] * camera.height], dtype=np.float64)
    uv, depth, in_front = project_points_pinhole(main_xyz, image, camera)
    in_bounds = (
        in_front
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    radius = depth_window_frac * min(camera.width, camera.height)
    near_target = np.linalg.norm(uv - target_px[None, :], axis=1) <= radius
    depth_candidates = depth[in_bounds & near_target]
    if depth_candidates.size < 32:
        depth_candidates = depth[in_bounds]
    if depth_candidates.size == 0:
        raise ValueError("No visible main-scene Gaussians found for camera-ray depth estimation")
    target_depth = float(np.quantile(depth_candidates, depth_quantile))
    ground_point = unproject_pinhole(target_px, target_depth, image, camera)

    rot = qvec2rotmat(image.qvec)
    right = rot.T[:, 0]
    down = rot.T[:, 1]
    forward = rot.T[:, 2]
    up = -down
    axes = np.stack([right, forward, up], axis=1)
    if np.linalg.det(axes) < 0:
        axes[:, 1] *= -1.0
    axes = apply_local_yaw(axes, yaw_deg)

    target_dims = object_box["dims"] * scale
    center_world = ground_point + up * (0.5 * target_dims[2])
    target_lo = -0.5 * target_dims
    target_hi = 0.5 * target_dims
    info = {
        "view_name": image.name,
        "target_uv": target_uv,
        "target_px": target_px,
        "target_depth": target_depth,
        "depth_candidates": int(depth_candidates.size),
        "depth_window_frac": depth_window_frac,
        "depth_quantile": depth_quantile,
        "yaw_deg": yaw_deg,
        "yaw_axis": "target_up",
        "ground_point": ground_point,
        "target_center_world": center_world,
    }
    return center_world, axes, target_lo, target_hi, info


def make_stack_target(
    main_box: Dict[str, np.ndarray],
    object_box: Dict[str, np.ndarray],
    scale: float,
    stack_axis: str,
    stack_side: str,
    gap: float,
    yaw_deg: float,
    target_xy: Tuple[float, float] | None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    axis_index = {"x": 0, "y": 1, "z": 2}[stack_axis]
    plane_indices = [idx for idx in range(3) if idx != axis_index]
    main_lo = main_box["local_lo"]
    main_hi = main_box["local_hi"]
    main_center = (main_lo + main_hi) * 0.5
    object_dims = object_box["dims"]
    target_dims = object_dims * scale

    center_world = main_center.copy()
    if target_xy is None:
        center_world[plane_indices] = main_center[plane_indices]
    else:
        target_xy_array = np.array(target_xy, dtype=np.float64)
        center_world[plane_indices[0]] = target_xy_array[0]
        center_world[plane_indices[1]] = target_xy_array[1]

    if stack_side == "positive":
        center_world[axis_index] = main_hi[axis_index] + gap + 0.5 * target_dims[axis_index]
    else:
        center_world[axis_index] = main_lo[axis_index] - gap - 0.5 * target_dims[axis_index]
    target_lo = -0.5 * target_dims
    target_hi = 0.5 * target_dims
    axes = rotation_about_axis(stack_axis, yaw_deg)
    info = {
        "stack_axis": stack_axis,
        "stack_side": stack_side,
        "gap": gap,
        "yaw_deg": yaw_deg,
        "target_xy": target_xy,
        "target_xy_axes": "".join("xyz"[idx] for idx in plane_indices),
        "main_axis_lo": main_lo,
        "main_axis_hi": main_hi,
        "object_axis_lo": object_box["local_lo"],
        "object_axis_hi": object_box["local_hi"],
        "target_center_world": center_world,
    }
    return center_world, axes, target_lo, target_hi, info


def keep_inside_pca_box(xyz: np.ndarray, box: Dict[str, np.ndarray], expansion: float) -> np.ndarray:
    if expansion <= 0:
        return np.ones(xyz.shape[0], dtype=bool)

    local = (xyz - box["origin"]) @ box["axes"]
    center = (box["local_lo"] + box["local_hi"]) * 0.5
    half = (box["local_hi"] - box["local_lo"]) * 0.5 * expansion
    lo = center - half
    hi = center + half
    return np.all((local >= lo) & (local <= hi), axis=1)


def opacity_keep(vertex: np.ndarray, opacity_min: float) -> np.ndarray:
    if opacity_min <= 0:
        return np.ones(vertex.shape[0], dtype=bool)
    if "opacity" not in (vertex.dtype.names or ()):
        raise ValueError("--object_opacity_min requires an opacity field in the object PLY")
    opacity = 1.0 / (1.0 + np.exp(-vertex["opacity"].astype(np.float64)))
    return opacity >= opacity_min


def numpy_json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    raise TypeError(type(value).__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main_ply", required=True, type=Path)
    parser.add_argument("--main_source", type=Path, help="Main COLMAP/3DGS source dir, required by camera_ray placement.")
    parser.add_argument("--placement_reference_ply", type=Path,
                        help="Optional PLY used only to compute placement boxes. The final merge still uses --main_ply.")
    parser.add_argument("--object_ply", required=True, type=Path)
    parser.add_argument("--output_ply", required=True, type=Path)
    parser.add_argument("--transformed_object_ply", type=Path)
    parser.add_argument("--transform_output", type=Path)
    parser.add_argument("--object_bbox_output", type=Path,
                        help="Optional JSON path for the transformed object's 3D bbox.")
    parser.add_argument("--placement_mode", choices=("pca_scene", "camera_ray", "stack_on_top"), default="pca_scene")
    parser.add_argument("--target_fracs", type=parse_pair, default=(0.58, 0.45),
                        help="Placement in main PCA box along the two largest axes, e.g. 0.58,0.45.")
    parser.add_argument("--view_name", default=None)
    parser.add_argument("--target_uv", type=parse_pair, default=(0.74, 0.70),
                        help="Normalized image position for camera_ray placement.")
    parser.add_argument("--depth_window_frac", type=float, default=0.08)
    parser.add_argument("--depth_quantile", type=float, default=0.50)
    parser.add_argument("--ground_offset_frac", type=float, default=0.02)
    parser.add_argument("--stack_axis", choices=("x", "y", "z"), default="z",
                        help="World axis used as up direction for stack_on_top placement.")
    parser.add_argument("--stack_side", choices=("positive", "negative"), default="positive",
                        help="Which side of --stack_axis to place the object on for stack_on_top.")
    parser.add_argument("--gap", type=float, default=0.03,
                        help="World-space gap for stack_on_top placement.")
    parser.add_argument("--yaw_deg", type=float, default=0.0,
                        help="Extra object yaw in degrees. For camera_ray/pca_scene it rotates around target local up; for stack_on_top around --stack_axis.")
    parser.add_argument("--target_xy", type=parse_pair, default=None,
                        help="Optional center on the two non-stack axes for stack_on_top. Defaults to main robust center.")
    parser.add_argument("--target_long_frac", type=float, default=0.22,
                        help="Object longest robust PCA extent as a fraction of main longest extent.")
    parser.add_argument("--scale", type=float, default=None,
                        help="Optional fixed similarity scale. Overrides --target_long_frac.")
    parser.add_argument("--object_keep_box_expansion", type=float, default=0.0,
                        help="If > 0, keep only object Gaussians inside its robust PCA box times this expansion.")
    parser.add_argument("--object_opacity_min", type=float, default=0.0,
                        help="If > 0, keep only object Gaussians with sigmoid(opacity) >= this threshold.")
    parser.add_argument("--q_low", type=float, default=0.01)
    parser.add_argument("--q_high", type=float, default=0.99)
    parser.add_argument("--sample_size", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    main_ply = load_ply(args.main_ply)
    object_ply = load_ply(args.object_ply)
    main_vertex = main_ply["vertex"].data
    object_vertex = object_ply["vertex"].data
    main_xyz = vertex_xyz(main_vertex)
    object_xyz = vertex_xyz(object_vertex)
    placement_vertex = main_vertex
    if args.placement_reference_ply:
        placement_reference_ply = load_ply(args.placement_reference_ply)
        placement_vertex = placement_reference_ply["vertex"].data
    placement_xyz = vertex_xyz(placement_vertex)

    main_box = robust_pca_box(placement_xyz, args.q_low, args.q_high, args.sample_size, args.seed)
    object_box = robust_pca_box(object_xyz, args.q_low, args.q_high, args.sample_size, args.seed + 1)
    main_axis_box = robust_axis_box(placement_xyz, args.q_low, args.q_high)
    object_axis_box = robust_axis_box(object_xyz, args.q_low, args.q_high)
    object_keep = (
        keep_inside_pca_box(object_xyz, object_box, args.object_keep_box_expansion)
        & opacity_keep(object_vertex, args.object_opacity_min)
    )
    object_vertex_for_output = object_vertex[object_keep]

    if args.scale is None and args.placement_mode == "stack_on_top":
        scale_guess = 1.0
    elif args.scale is None:
        scale_guess = args.target_long_frac * main_box["dims"][0] / max(object_box["dims"][0], 1e-12)
    else:
        scale_guess = args.scale
    if scale_guess <= 0:
        raise ValueError("scale must be positive")

    placement_info = {"mode": args.placement_mode}
    source_box = object_box
    if args.placement_mode == "pca_scene":
        target_lo_abs, target_hi_abs = make_target_box(
            main_box,
            object_box,
            scale_guess,
            args.target_fracs,
            args.ground_offset_frac,
        )
        target_center_local = (target_lo_abs + target_hi_abs) * 0.5
        target_dims = target_hi_abs - target_lo_abs
        target_origin = main_box["origin"] + target_center_local @ main_box["axes"].T
        target_axes = apply_local_yaw(main_box["axes"], args.yaw_deg)
        target_lo = -0.5 * target_dims
        target_hi = 0.5 * target_dims
        placement_info.update({"yaw_deg": args.yaw_deg, "yaw_axis": "target_pca_local_z"})
    elif args.placement_mode == "camera_ray":
        if args.main_source is None:
            raise ValueError("--main_source is required when --placement_mode camera_ray")
        target_origin, target_axes, target_lo, target_hi, camera_info = make_camera_ray_target(
            main_xyz=main_xyz,
            main_source=args.main_source,
            object_box=object_box,
            scale=scale_guess,
            view_name=args.view_name,
            target_uv=args.target_uv,
            depth_window_frac=args.depth_window_frac,
            depth_quantile=args.depth_quantile,
            yaw_deg=args.yaw_deg,
        )
        placement_info.update(camera_info)
    else:
        source_box = object_axis_box
        target_origin, target_axes, target_lo, target_hi, stack_info = make_stack_target(
            main_box=main_axis_box,
            object_box=object_axis_box,
            scale=scale_guess,
            stack_axis=args.stack_axis,
            stack_side=args.stack_side,
            gap=args.gap,
            yaw_deg=args.yaw_deg,
            target_xy=args.target_xy,
        )
        placement_info.update(stack_info)

    src_corners = box_corners(source_box["origin"], source_box["axes"], source_box["local_lo"], source_box["local_hi"])
    dst_corners = box_corners(target_origin, target_axes, target_lo, target_hi)
    scale, rotation, translation = umeyama_similarity(src_corners, dst_corners)

    transformed_object = transform_object_vertex(object_vertex_for_output, scale, rotation, translation)
    transformed_object = compatible_vertex_copy(transformed_object, main_vertex.dtype)
    merged_vertex = np.concatenate([main_vertex, transformed_object])
    transformed_object_xyz = vertex_xyz(transformed_object)
    transformed_object_bbox = bbox_summary(transformed_object_xyz)
    target_box_summary = oriented_box_summary(target_origin, target_axes, target_lo, target_hi)

    elements = []
    for element in main_ply.elements:
        if element.name == "vertex":
            elements.append(PlyElement.describe(merged_vertex, "vertex"))
        else:
            elements.append(element)

    args.output_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData(elements, text=main_ply.text, byte_order=main_ply.byte_order, comments=main_ply.comments).write(args.output_ply)

    if args.transformed_object_ply:
        args.transformed_object_ply.parent.mkdir(parents=True, exist_ok=True)
        PlyData(
            [PlyElement.describe(transformed_object, "vertex")],
            text=main_ply.text,
            byte_order=main_ply.byte_order,
            comments=main_ply.comments,
        ).write(args.transformed_object_ply)

    summary = {
        "main_ply": str(args.main_ply),
        "placement_reference_ply": str(args.placement_reference_ply) if args.placement_reference_ply else None,
        "object_ply": str(args.object_ply),
        "output_ply": str(args.output_ply),
        "transformed_object_ply": str(args.transformed_object_ply) if args.transformed_object_ply else None,
        "main_gaussians": int(main_vertex.shape[0]),
        "placement_reference_gaussians": int(placement_vertex.shape[0]),
        "object_gaussians": int(object_vertex.shape[0]),
        "object_gaussians_after_box_filter": int(object_vertex_for_output.shape[0]),
        "object_opacity_min": args.object_opacity_min,
        "merged_gaussians": int(merged_vertex.shape[0]),
        "scale": scale,
        "rotation": rotation,
        "translation": translation,
        "target_fracs": args.target_fracs,
        "placement": placement_info,
        "ground_offset_frac": args.ground_offset_frac,
        "target_long_frac": args.target_long_frac,
        "object_keep_box_expansion": args.object_keep_box_expansion,
        "placement_pca_dims": main_box["dims"],
        "placement_axis_dims": main_axis_box["dims"],
        "object_pca_dims": object_box["dims"],
        "target_local_lo": target_lo,
        "target_local_hi": target_hi,
        "placement_pca_axes_columns": main_box["axes"],
        "object_pca_axes_columns": object_box["axes"],
        "target_box": target_box_summary,
        "transformed_object_bbox": transformed_object_bbox,
    }

    if args.transform_output:
        args.transform_output.parent.mkdir(parents=True, exist_ok=True)
        args.transform_output.write_text(json.dumps(summary, indent=2, default=numpy_json) + "\n")

    if args.object_bbox_output:
        bbox_report = {
            "object_ply": str(args.object_ply),
            "transformed_object_ply": str(args.transformed_object_ply) if args.transformed_object_ply else None,
            "output_ply": str(args.output_ply),
            "placement_reference_ply": str(args.placement_reference_ply) if args.placement_reference_ply else None,
            "placement": placement_info,
            "scale": scale,
            "rotation": rotation,
            "translation": translation,
            "target_box": target_box_summary,
            "axis_aligned_bbox": transformed_object_bbox,
        }
        args.object_bbox_output.parent.mkdir(parents=True, exist_ok=True)
        args.object_bbox_output.write_text(json.dumps(bbox_report, indent=2, default=numpy_json) + "\n")

    print(json.dumps(summary, indent=2, default=numpy_json))


if __name__ == "__main__":
    main()
