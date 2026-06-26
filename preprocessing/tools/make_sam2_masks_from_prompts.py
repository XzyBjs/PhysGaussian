#!/usr/bin/env python3
"""Generate SAM2 masks from coarse mask-derived prompts.

This script uses an existing rough foreground mask only as a prompt source:
it extracts a bounding box and sparse positive/negative points, runs SAM2 on
the RGB image, and selects the SAM2 prediction that best agrees with the rough
mask. The output masks should be sharper than the rough masks while keeping the
same target object.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Iterable

import cv2
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def image_paths(image_dir: Path) -> list[Path]:
    return sorted(p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def mask_candidates(mask_dir: Path, image_path: Path) -> Iterable[Path]:
    yield mask_dir / image_path.name
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
        yield mask_dir / f"{image_path.stem}{ext}"


def find_mask(mask_dir: Path, image_path: Path) -> Path | None:
    for path in mask_candidates(mask_dir, image_path):
        if path.exists():
            return path
    return None


def load_image(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))


def load_mask(path: Path, size: tuple[int, int], threshold: int) -> np.ndarray:
    mask = Image.open(path).convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.Resampling.NEAREST)
    return np.asarray(mask) >= threshold


def clean_rough_mask(mask: np.ndarray, close: int, open_: int) -> np.ndarray:
    src = mask.astype(np.uint8)
    if close > 0:
        kernel = np.ones((2 * close + 1, 2 * close + 1), np.uint8)
        src = cv2.morphologyEx(src, cv2.MORPH_CLOSE, kernel)
    if open_ > 0:
        kernel = np.ones((2 * open_ + 1, 2 * open_ + 1), np.uint8)
        src = cv2.morphologyEx(src, cv2.MORPH_OPEN, kernel)
    return src.astype(bool)


def bbox_from_mask(mask: np.ndarray, pad_ratio: float) -> np.ndarray | None:
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    h, w = mask.shape
    pad = int(round(max(x1 - x0 + 1, y1 - y0 + 1) * pad_ratio))
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(w - 1, x1 + pad)
    y1 = min(h - 1, y1 + pad)
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def farthest_points(mask: np.ndarray, count: int) -> list[tuple[float, float]]:
    if count <= 0 or not np.any(mask):
        return []

    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    points: list[tuple[float, float]] = []
    work = dist.copy()
    radius = max(8, int(round(min(mask.shape) * 0.035)))
    for _ in range(count):
        _, value, _, max_loc = cv2.minMaxLoc(work)
        if value <= 0:
            break
        x, y = max_loc
        points.append((float(x), float(y)))
        cv2.circle(work, (x, y), radius, 0.0, thickness=-1)
    return points


def negative_points(mask: np.ndarray, box: np.ndarray, count: int) -> list[tuple[float, float]]:
    if count <= 0:
        return []

    h, w = mask.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    ring = np.zeros_like(mask, dtype=bool)
    pad = max(16, int(round(max(x1 - x0 + 1, y1 - y0 + 1) * 0.08)))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w - 1, x1 + pad), min(h - 1, y1 + pad)
    ring[ry0 : ry1 + 1, rx0 : rx1 + 1] = True
    ring[y0 : y1 + 1, x0 : x1 + 1] = False
    ring &= ~mask
    if not np.any(ring):
        ring = ~mask

    ys, xs = np.where(ring)
    if xs.size == 0:
        return []

    candidates = np.stack([xs, ys], axis=1).astype(np.float32)
    center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float32)
    order = np.argsort(np.linalg.norm(candidates - center[None, :], axis=1))
    chosen = candidates[order[np.linspace(0, len(order) - 1, min(count, len(order)), dtype=int)]]
    return [(float(x), float(y)) for x, y in chosen]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def choose_prediction(
    masks: np.ndarray,
    scores: np.ndarray,
    rough: np.ndarray,
    min_area_ratio: float,
    max_area_ratio: float,
) -> tuple[np.ndarray, int, float]:
    image_area = rough.shape[0] * rough.shape[1]
    rough_area = max(1, int(rough.sum()))
    best_idx = 0
    best_value = -1e9

    for idx, mask in enumerate(masks):
        pred = mask.astype(bool)
        area = int(pred.sum())
        area_ratio = area / image_area
        area_to_rough = area / rough_area
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            area_penalty = 1.0
        else:
            area_penalty = 0.0

        value = iou(pred, rough) + 0.05 * float(scores[idx]) - 0.1 * abs(np.log(max(area_to_rough, 1e-6)))
        value -= area_penalty
        if value > best_value:
            best_idx = idx
            best_value = value

    return masks[best_idx].astype(bool), best_idx, float(best_value)


def overlay_image(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    color = np.array([30, 200, 255], dtype=np.uint8)
    overlay[mask] = (0.55 * overlay[mask] + 0.45 * color).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
    return overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_dir", required=True, type=Path)
    parser.add_argument("--prompt_mask_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model_cfg", default="configs/sam2.1/sam2.1_hiera_l.yaml")
    parser.add_argument("--mask_threshold", default=128, type=int)
    parser.add_argument("--box_pad_ratio", default=0.02, type=float)
    parser.add_argument("--positive_points", default=3, type=int)
    parser.add_argument("--negative_points", default=4, type=int)
    parser.add_argument("--rough_close", default=2, type=int)
    parser.add_argument("--rough_open", default=1, type=int)
    parser.add_argument("--min_area_ratio", default=0.01, type=float)
    parser.add_argument("--max_area_ratio", default=0.85, type=float)
    parser.add_argument("--max_images", default=-1, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preview_dir", type=Path)
    parser.add_argument("--stats_output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    sam2_root = repo_root / "third_party" / "sam2"
    if sam2_root.exists() and str(sam2_root) not in sys.path:
        sys.path.insert(0, str(sam2_root))

    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_sam2(args.model_cfg, str(args.checkpoint), device=device)
    predictor = SAM2ImagePredictor(model)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    paths = image_paths(args.image_dir)
    if args.max_images > 0:
        paths = paths[: args.max_images]

    stats = []
    context = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.cpu.amp.autocast(enabled=False)
    with torch.inference_mode(), context:
        for image_path in tqdm(paths, desc="SAM2 masks"):
            prompt_path = find_mask(args.prompt_mask_dir, image_path)
            if prompt_path is None:
                stats.append({"image": image_path.name, "used": False, "reason": "missing prompt mask"})
                continue

            image = load_image(image_path)
            h, w = image.shape[:2]
            rough = load_mask(prompt_path, (w, h), args.mask_threshold)
            rough = clean_rough_mask(rough, args.rough_close, args.rough_open)
            box = bbox_from_mask(rough, args.box_pad_ratio)
            if box is None:
                stats.append({"image": image_path.name, "used": False, "reason": "empty prompt mask"})
                continue

            pos = farthest_points(rough, args.positive_points)
            neg = negative_points(rough, box, args.negative_points)
            points = np.array(pos + neg, dtype=np.float32)
            labels = np.array([1] * len(pos) + [0] * len(neg), dtype=np.int32)
            if points.size == 0:
                points = None
                labels = None

            predictor.set_image(image)
            masks, scores, _ = predictor.predict(
                point_coords=points,
                point_labels=labels,
                box=box,
                multimask_output=True,
            )
            mask, selected_idx, selected_value = choose_prediction(
                masks,
                scores,
                rough,
                args.min_area_ratio,
                args.max_area_ratio,
            )

            out_path = args.output_dir / f"{image_path.stem}.png"
            Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(out_path)
            if args.preview_dir:
                Image.fromarray(overlay_image(image, mask)).save(args.preview_dir / f"{image_path.stem}.jpg")

            stats.append(
                {
                    "image": image_path.name,
                    "used": True,
                    "prompt_mask": str(prompt_path),
                    "output_mask": str(out_path),
                    "bbox": [float(v) for v in box.tolist()],
                    "positive_points": len(pos),
                    "negative_points": len(neg),
                    "selected_idx": int(selected_idx),
                    "sam2_score": float(scores[selected_idx]),
                    "selection_score": selected_value,
                    "rough_area": int(rough.sum()),
                    "sam2_area": int(mask.sum()),
                    "iou_with_prompt": iou(mask, rough),
                }
            )

    if args.stats_output:
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.stats_output.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    used = [s for s in stats if s.get("used")]
    print(
        json.dumps(
            {
                "images": len(paths),
                "used": len(used),
                "output_dir": str(args.output_dir),
                "mean_iou_with_prompt": float(np.mean([s["iou_with_prompt"] for s in used])) if used else None,
                "mean_area_ratio_to_prompt": float(np.mean([s["sam2_area"] / max(1, s["rough_area"]) for s in used])) if used else None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
