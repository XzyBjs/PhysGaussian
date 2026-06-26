#!/usr/bin/env python3
"""Generate rough foreground masks with OpenCV GrabCut.

This is a quick bootstrapper for object-extraction experiments when no SAM
masks are available yet. It initializes GrabCut with a relative rectangle and
writes one binary mask per image.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_rect(value: str) -> tuple[float, float, float, float]:
    parts = [float(v) for v in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("rectangle must be left,top,right,bottom")
    left, top, right, bottom = parts
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        raise argparse.ArgumentTypeError("rectangle values must be normalized to [0, 1]")
    return left, top, right, bottom


def image_paths(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def resize_for_grabcut(bgr: np.ndarray, max_size: int) -> tuple[np.ndarray, float]:
    height, width = bgr.shape[:2]
    if max_size <= 0 or max(height, width) <= max_size:
        return bgr, 1.0
    scale = max_size / float(max(height, width))
    resized = cv2.resize(bgr, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def grabcut_mask(
    image_path: Path,
    rect_ratio: tuple[float, float, float, float],
    iterations: int,
    max_size: int,
) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    full_height, full_width = bgr.shape[:2]
    work_bgr, scale = resize_for_grabcut(bgr, max_size)
    height, width = work_bgr.shape[:2]
    left, top, right, bottom = rect_ratio
    x0 = int(round(left * width))
    y0 = int(round(top * height))
    x1 = int(round(right * width))
    y1 = int(round(bottom * height))
    rect = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    labels = np.zeros((height, width), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(work_bgr, labels, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    mask = np.where((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if scale != 1.0:
        mask = cv2.resize(mask, (full_width, full_height), interpolation=cv2.INTER_NEAREST)
    return mask


def refine(mask: np.ndarray, close: int, open_: int) -> np.ndarray:
    if close > 0:
        kernel = np.ones((2 * close + 1, 2 * close + 1), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if open_ > 0:
        kernel = np.ones((2 * open_ + 1, 2 * open_ + 1), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument(
        "--rect",
        default="0.05,0.12,0.88,0.92",
        type=parse_rect,
        help="Normalized GrabCut rectangle: left,top,right,bottom",
    )
    parser.add_argument("--iterations", default=5, type=int)
    parser.add_argument("--max_size", default=512, type=int, help="Run GrabCut on a resized image with this max side")
    parser.add_argument("--close", default=3, type=int, help="Morphological close radius in pixels")
    parser.add_argument("--open", default=1, type=int, dest="open_", help="Morphological open radius in pixels")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = image_paths(args.image_dir)
    if not paths:
        raise FileNotFoundError(f"No images found in {args.image_dir}")

    for idx, image_path in enumerate(paths, start=1):
        mask = grabcut_mask(image_path, args.rect, args.iterations, args.max_size)
        mask = refine(mask, args.close, args.open_)
        cv2.imwrite(str(args.output_dir / f"{image_path.stem}.png"), mask)
        if idx % 25 == 0 or idx == len(paths):
            print(f"{idx}/{len(paths)} masks written")


if __name__ == "__main__":
    main()
