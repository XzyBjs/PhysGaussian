#!/usr/bin/env python3
"""Prune 3DGS Gaussians using multi-view 2D foreground masks.

This is a lightweight baseline for object extraction:
project each Gaussian center into every COLMAP training view, count how often it
falls inside a foreground mask, and keep Gaussians whose foreground ratio passes
a threshold.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement


REPO_ROOT = Path(__file__).resolve().parents[1]
GS_ROOT = REPO_ROOT / "gaussian-splatting"
if str(GS_ROOT) not in sys.path:
    sys.path.insert(0, str(GS_ROOT))

from scene.colmap_loader import (  # noqa: E402
    qvec2rotmat,
    read_extrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_binary,
    read_intrinsics_text,
)
from utils.graphics_utils import fov2focal  # noqa: E402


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


def read_blender_views(source_dir: Path, transforms_file: str, image_extension: str) -> Sequence[SimpleNamespace]:
    transforms_path = source_dir / transforms_file
    if not transforms_path.exists():
        raise FileNotFoundError(f"Could not find Blender transforms file: {transforms_path}")

    contents = json.loads(transforms_path.read_text(encoding="utf-8"))
    fovx = float(contents["camera_angle_x"])
    views = []

    for idx, frame in enumerate(contents["frames"]):
        frame_path = frame["file_path"]
        image_path = source_dir / f"{frame_path}{image_extension}"
        with Image.open(image_path) as image:
            width, height = image.size

        # Match gaussian-splatting/scene/dataset_readers.py exactly.
        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        rot_t = np.transpose(w2c[:3, :3])
        trans = w2c[:3, 3]
        fx = fov2focal(fovx, width)
        fy = fov2focal(fovx, width)
        fovy = 2.0 * math.atan(height / (2.0 * fy))
        fy = fov2focal(fovy, height)

        views.append(
            SimpleNamespace(
                name=Path(frame_path).stem,
                image_name=Path(frame_path).stem,
                width=width,
                height=height,
                R=rot_t,
                T=trans,
                fx=fx,
                fy=fy,
                cx=width * 0.5,
                cy=height * 0.5,
                uid=idx,
            )
        )

    return views


def camera_params(camera) -> Tuple[str, float, float, float, float, Tuple[float, ...]]:
    model = camera.model.upper()
    params = tuple(float(v) for v in camera.params)

    if model == "SIMPLE_PINHOLE":
        f, cx, cy = params[:3]
        return model, f, f, cx, cy, ()
    if model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
        return model, fx, fy, cx, cy, ()
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k = params[:4]
        return model, f, f, cx, cy, (k,)
    if model == "RADIAL":
        f, cx, cy, k1, k2 = params[:5]
        return model, f, f, cx, cy, (k1, k2)
    if model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = params[:8]
        return model, fx, fy, cx, cy, (k1, k2, p1, p2)

    raise ValueError(f"Unsupported COLMAP camera model: {camera.model}")


def project_points(xyz: np.ndarray, image, camera) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points into a COLMAP image.

    Returns pixel coordinates, depth, and an in-front mask.
    """

    rot = qvec2rotmat(image.qvec)
    trans = np.asarray(image.tvec, dtype=np.float64)
    cam_xyz = xyz @ rot.T + trans[None, :]
    depth = cam_xyz[:, 2]
    in_front = depth > 1e-8

    z = np.where(in_front, depth, 1.0)
    x = cam_xyz[:, 0] / z
    y = cam_xyz[:, 1] / z

    model, fx, fy, cx, cy, distortion = camera_params(camera)
    if model in {"SIMPLE_RADIAL", "RADIAL", "OPENCV"}:
        r2 = x * x + y * y
        if model == "SIMPLE_RADIAL":
            (k1,) = distortion
            radial = 1.0 + k1 * r2
            x = x * radial
            y = y * radial
        elif model == "RADIAL":
            k1, k2 = distortion
            radial = 1.0 + k1 * r2 + k2 * r2 * r2
            x = x * radial
            y = y * radial
        else:
            k1, k2, p1, p2 = distortion
            radial = 1.0 + k1 * r2 + k2 * r2 * r2
            x_dist = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            y_dist = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            x, y = x_dist, y_dist

    uv = np.stack([fx * x + cx, fy * y + cy], axis=1)
    return uv, depth, in_front


def project_points_blender(xyz: np.ndarray, view) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam_xyz = xyz @ view.R + view.T[None, :]
    depth = cam_xyz[:, 2]
    in_front = depth > 1e-8

    z = np.where(in_front, depth, 1.0)
    x = cam_xyz[:, 0] / z
    y = cam_xyz[:, 1] / z
    uv = np.stack([view.fx * x + view.cx, view.fy * y + view.cy], axis=1)
    return uv, depth, in_front


def candidate_mask_paths(mask_dir: Path, image_name: str) -> Iterable[Path]:
    image_path = Path(image_name)
    stem = image_path.stem
    yield mask_dir / image_name
    yield mask_dir / image_path.name
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        yield mask_dir / f"{stem}{ext}"


def find_mask(mask_dir: Path, image_name: str) -> Optional[Path]:
    for path in candidate_mask_paths(mask_dir, image_name):
        if path.exists():
            return path
    return None


def load_mask(path: Path, threshold: int) -> np.ndarray:
    mask = Image.open(path).convert("L")
    return np.asarray(mask) >= threshold


def erode_or_dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels == 0:
        return mask

    try:
        import cv2
    except ImportError as exc:
        raise ImportError("--mask_morphology requires opencv-python") from exc

    kernel_size = 2 * abs(pixels) + 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    src = mask.astype(np.uint8)
    if pixels > 0:
        return cv2.dilate(src, kernel, iterations=1).astype(bool)
    return cv2.erode(src, kernel, iterations=1).astype(bool)


def load_xyz_from_ply(ply_path: Path) -> Tuple[PlyData, np.ndarray]:
    ply = PlyData.read(ply_path)
    vertex = ply["vertex"]
    xyz = np.stack([np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])], axis=1)
    return ply, xyz.astype(np.float64, copy=False)


def write_pruned_ply(ply: PlyData, keep: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    elements = []
    for element in ply.elements:
        if element.name == "vertex":
            elements.append(PlyElement.describe(element.data[keep], "vertex"))
        else:
            elements.append(element)
    PlyData(elements, text=ply.text, byte_order=ply.byte_order, comments=ply.comments).write(output_path)


def largest_dbscan_component(xyz: np.ndarray, keep: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as exc:
        raise ImportError("--dbscan_eps requires scikit-learn") from exc

    kept_idx = np.flatnonzero(keep)
    if kept_idx.size == 0:
        return keep

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(xyz[kept_idx])
    valid = labels >= 0
    if not np.any(valid):
        return keep

    label_values, counts = np.unique(labels[valid], return_counts=True)
    largest = label_values[np.argmax(counts)]
    clustered_keep = np.zeros_like(keep)
    clustered_keep[kept_idx[labels == largest]] = True
    return clustered_keep


def score_gaussians(
    xyz: np.ndarray,
    images: Dict[int, object] | Sequence[object],
    cameras: Optional[Dict[int, object]],
    mask_dir: Path,
    mask_threshold: int,
    mask_morphology: int,
    max_views: int,
    camera_format: str,
) -> Tuple[np.ndarray, np.ndarray, list]:
    fg_votes = np.zeros(xyz.shape[0], dtype=np.uint32)
    valid_votes = np.zeros(xyz.shape[0], dtype=np.uint32)
    view_stats = []

    sorted_images = sorted(images.values(), key=lambda im: im.name) if isinstance(images, dict) else sorted(images, key=lambda im: im.name)
    if max_views > 0:
        indices = np.linspace(0, len(sorted_images) - 1, max_views, dtype=int)
        sorted_images = [sorted_images[i] for i in indices]

    for image in sorted_images:
        mask_path = find_mask(mask_dir, image.name)
        if mask_path is None:
            view_stats.append({"image": image.name, "used": False, "reason": "missing mask"})
            continue

        mask = erode_or_dilate(load_mask(mask_path, mask_threshold), mask_morphology)
        if camera_format == "colmap":
            if cameras is None:
                raise ValueError("COLMAP projection requires cameras")
            camera = cameras[image.camera_id]
            uv, _, in_front = project_points(xyz, image, camera)
            width, height = camera.width, camera.height
        elif camera_format == "blender":
            camera = image
            uv, _, in_front = project_points_blender(xyz, image)
            width, height = image.width, image.height
        else:
            raise ValueError(f"Unsupported camera format: {camera_format}")

        u = np.rint(uv[:, 0]).astype(np.int64)
        v = np.rint(uv[:, 1]).astype(np.int64)
        in_bounds = (
            in_front
            & (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )
        if mask.shape[:2] != (height, width):
            mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
            mask_img = mask_img.resize((width, height), Image.Resampling.NEAREST)
            mask = np.asarray(mask_img) > 0

        fg = np.zeros(xyz.shape[0], dtype=bool)
        fg[in_bounds] = mask[v[in_bounds], u[in_bounds]]
        fg_votes += fg.astype(np.uint32)
        valid_votes += in_bounds.astype(np.uint32)

        view_stats.append(
            {
                "image": image.name,
                "mask": str(mask_path),
                "used": True,
                "valid_projected": int(in_bounds.sum()),
                "foreground_projected": int(fg.sum()),
            }
        )

    score = np.zeros(xyz.shape[0], dtype=np.float32)
    valid = valid_votes > 0
    score[valid] = fg_votes[valid] / valid_votes[valid]
    return score, valid_votes, view_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ply", required=True, type=Path, help="Input 3DGS point_cloud.ply")
    parser.add_argument("--source", required=True, type=Path, help="3DGS/COLMAP dataset directory")
    parser.add_argument("--mask_dir", required=True, type=Path, help="Directory with foreground masks")
    parser.add_argument("--output_ply", required=True, type=Path, help="Output pruned point_cloud.ply")
    parser.add_argument("--sparse_dir", default="sparse/0", help="COLMAP sparse directory under --source")
    parser.add_argument(
        "--camera_format",
        choices=("auto", "colmap", "blender"),
        default="auto",
        help="Camera format to use for projection",
    )
    parser.add_argument("--transforms_file", default="transforms_train.json", help="Blender transforms file under --source")
    parser.add_argument("--image_extension", default=".png", help="Blender image extension")
    parser.add_argument("--threshold", default=0.5, type=float, help="Foreground score threshold")
    parser.add_argument("--mask_threshold", default=128, type=int, help="Pixel threshold for binary masks")
    parser.add_argument(
        "--mask_morphology",
        default=0,
        type=int,
        help="Dilate masks by N pixels if positive, erode by N pixels if negative",
    )
    parser.add_argument("--max_views", default=-1, type=int, help="Use at most this many evenly spaced views")
    parser.add_argument("--min_valid_views", default=1, type=int, help="Drop Gaussians seen by fewer views")
    parser.add_argument("--score_output", type=Path, help="Optional .npy file for foreground scores")
    parser.add_argument("--stats_output", type=Path, help="Optional .json summary")
    parser.add_argument("--dbscan_eps", type=float, default=0.0, help="Keep largest DBSCAN cluster if > 0")
    parser.add_argument("--dbscan_min_samples", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_format = args.camera_format
    if camera_format == "auto":
        if (args.source / args.sparse_dir / "images.bin").exists() or (args.source / args.sparse_dir / "images.txt").exists():
            camera_format = "colmap"
        elif (args.source / args.transforms_file).exists():
            camera_format = "blender"
        else:
            raise FileNotFoundError(f"Could not infer camera format from {args.source}")

    if camera_format == "colmap":
        sparse_dir = args.source / args.sparse_dir
        images, cameras = read_colmap_model(sparse_dir)
    elif camera_format == "blender":
        images = read_blender_views(args.source, args.transforms_file, args.image_extension)
        cameras = None
    else:
        raise ValueError(f"Unsupported camera format: {camera_format}")

    ply, xyz = load_xyz_from_ply(args.ply)

    score, valid_votes, view_stats = score_gaussians(
        xyz=xyz,
        images=images,
        cameras=cameras,
        mask_dir=args.mask_dir,
        mask_threshold=args.mask_threshold,
        mask_morphology=args.mask_morphology,
        max_views=args.max_views,
        camera_format=camera_format,
    )

    keep = (score > args.threshold) & (valid_votes >= args.min_valid_views)
    before_cluster_count = int(keep.sum())
    if args.dbscan_eps > 0:
        keep = largest_dbscan_component(xyz, keep, args.dbscan_eps, args.dbscan_min_samples)

    write_pruned_ply(ply, keep, args.output_ply)

    if args.score_output:
        args.score_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.score_output, score)

    used_views = [v for v in view_stats if v.get("used")]
    summary = {
        "input_ply": str(args.ply),
        "output_ply": str(args.output_ply),
        "source": str(args.source),
        "mask_dir": str(args.mask_dir),
        "camera_format": camera_format,
        "num_gaussians": int(xyz.shape[0]),
        "kept_gaussians": int(keep.sum()),
        "kept_before_dbscan": before_cluster_count,
        "threshold": args.threshold,
        "min_valid_views": args.min_valid_views,
        "used_views": len(used_views),
        "missing_mask_views": len(view_stats) - len(used_views),
        "mean_score_seen": float(score[valid_votes > 0].mean()) if np.any(valid_votes > 0) else math.nan,
        "view_stats": view_stats,
    }
    if args.stats_output:
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.stats_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({k: v for k, v in summary.items() if k != "view_stats"}, indent=2))


if __name__ == "__main__":
    main()
