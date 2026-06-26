#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def load_colmap_loader(gs_root: Path):
    loader_path = gs_root / "scene" / "colmap_loader.py"
    spec = importlib.util.spec_from_file_location("colmap_loader_direct", loader_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {loader_path}")
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    return loader


def main() -> None:
    parser = argparse.ArgumentParser(description="Print render index to COLMAP image-name mapping.")
    parser.add_argument("--scene", required=True, type=Path, help="Scene root containing sparse/0/images.bin")
    parser.add_argument("--gs-root", default="gaussian-splatting", type=Path, help="Path to gaussian-splatting code")
    args = parser.parse_args()

    loader = load_colmap_loader(args.gs_root)
    images = loader.read_extrinsics_binary(args.scene / "sparse" / "0" / "images.bin")
    names = sorted(image.name for image in images.values())
    for idx, name in enumerate(names):
        print(f"{idx:05d}.png -> {name}")


if __name__ == "__main__":
    main()
