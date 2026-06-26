#!/usr/bin/env python3
"""Export COLMAP cameras/extrinsics to JSON and NPZ.

The output keeps both COLMAP's world-to-camera convention and the inverse
camera-to-world transform so downstream users do not need to guess.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "gaussian-splatting"))

from scene.colmap_loader import (  # noqa: E402
    read_extrinsics_binary,
    read_extrinsics_text,
    read_intrinsics_binary,
    read_intrinsics_text,
)


def read_colmap_model(sparse_dir: Path):
    cameras_bin = sparse_dir / "cameras.bin"
    images_bin = sparse_dir / "images.bin"
    if cameras_bin.exists() and images_bin.exists():
        return read_intrinsics_binary(cameras_bin), read_extrinsics_binary(images_bin)

    cameras_txt = sparse_dir / "cameras.txt"
    images_txt = sparse_dir / "images.txt"
    if cameras_txt.exists() and images_txt.exists():
        return read_intrinsics_text(cameras_txt), read_extrinsics_text(images_txt)

    raise FileNotFoundError(f"No COLMAP cameras/images files found in {sparse_dir}")


def intrinsic_from_colmap(camera) -> tuple[float, float, float, float]:
    params = camera.params
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = params[:4]
    elif camera.model == "SIMPLE_PINHOLE":
        fx = fy = params[0]
        cx, cy = params[1:3]
    else:
        raise ValueError(f"Unsupported camera model for export: {camera.model}")
    return float(fx), float(fy), float(cx), float(cy)


def maybe_scaled_intrinsic(scene_dir: Path, image_dir_name: str | None, camera, image_name: str):
    fx, fy, cx, cy = intrinsic_from_colmap(camera)
    width = int(camera.width)
    height = int(camera.height)
    scale_x = 1.0
    scale_y = 1.0

    if image_dir_name:
        image_path = scene_dir / image_dir_name / image_name
        with Image.open(image_path) as img:
            width, height = img.size
        scale_x = width / float(camera.width)
        scale_y = height / float(camera.height)
        fx *= scale_x
        cx *= scale_x
        fy *= scale_y
        cy *= scale_y

    K = np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return width, height, fx, fy, cx, cy, scale_x, scale_y, K


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True, type=Path, help="Scene root with sparse/0")
    parser.add_argument("--sparse", default="sparse/0", help="COLMAP sparse directory under scene")
    parser.add_argument(
        "--images",
        default=None,
        help="Optional image directory. If set, intrinsics are scaled to these image sizes.",
    )
    parser.add_argument("--json-out", required=True, type=Path)
    parser.add_argument("--npz-out", required=True, type=Path)
    args = parser.parse_args()

    scene_dir = args.scene
    sparse_dir = scene_dir / args.sparse
    cameras, images = read_colmap_model(sparse_dir)

    records = []
    names = []
    Ks = []
    w2cs = []
    c2ws = []
    centers = []
    widths = []
    heights = []

    for image_id in sorted(images):
        extr = images[image_id]
        camera = cameras[extr.camera_id]
        width, height, fx, fy, cx, cy, sx, sy, K = maybe_scaled_intrinsic(
            scene_dir, args.images, camera, extr.name
        )

        R_w2c = extr.qvec2rotmat()
        t_w2c = np.asarray(extr.tvec, dtype=np.float64)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = t_w2c
        c2w = np.linalg.inv(w2c)
        center = c2w[:3, 3]

        record = {
            "image_id": int(extr.id),
            "image_name": extr.name,
            "camera_id": int(extr.camera_id),
            "camera_model": camera.model,
            "width": int(width),
            "height": int(height),
            "scale_from_colmap": [float(sx), float(sy)],
            "fx": float(fx),
            "fy": float(fy),
            "cx": float(cx),
            "cy": float(cy),
            "K": K.tolist(),
            "qvec_colmap_wxyz": np.asarray(extr.qvec, dtype=np.float64).tolist(),
            "tvec_colmap": t_w2c.tolist(),
            "R_world_to_camera": R_w2c.tolist(),
            "world_to_camera": w2c.tolist(),
            "camera_to_world": c2w.tolist(),
            "camera_center_world": center.tolist(),
        }
        records.append(record)
        names.append(extr.name)
        Ks.append(K)
        w2cs.append(w2c)
        c2ws.append(c2w)
        centers.append(center)
        widths.append(width)
        heights.append(height)

    output = {
        "scene": str(scene_dir),
        "sparse_dir": str(sparse_dir),
        "image_dir": args.images,
        "convention": {
            "world_to_camera": "COLMAP convention: x_cam = R @ x_world + t",
            "camera_to_world": "inverse(world_to_camera)",
            "qvec_colmap_wxyz": "COLMAP quaternion order [qw, qx, qy, qz]",
            "K": "pixel intrinsics for the exported width/height",
        },
        "num_cameras": len(records),
        "cameras": records,
    }

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    np.savez_compressed(
        args.npz_out,
        names=np.asarray(names),
        K=np.stack(Ks),
        world_to_camera=np.stack(w2cs),
        camera_to_world=np.stack(c2ws),
        camera_center_world=np.stack(centers),
        width=np.asarray(widths, dtype=np.int32),
        height=np.asarray(heights, dtype=np.int32),
    )
    print(f"Exported {len(records)} cameras")
    print(f"JSON: {args.json_out}")
    print(f"NPZ:  {args.npz_out}")


if __name__ == "__main__":
    main()
