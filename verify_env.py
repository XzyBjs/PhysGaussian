#!/usr/bin/env python3
"""Quick environment check for the kitchen+truck MPM simulation."""

import importlib
import sys


def check_module(name, import_name=None):
    """Try importing a module and print [OK] or [FAIL]."""
    target = import_name or name
    try:
        mod = importlib.import_module(target)
        print(f"[OK]   {name}")
        return mod
    except Exception as e:
        print(f"[FAIL] {name}: {e}")
        return None


def main():
    print("Python:", sys.version)
    print("-" * 40)

    # Core deep-learning / CUDA
    torch = check_module("torch")
    if torch is not None:
        print(f"       torch version: {torch.__version__}")
        print(f"       CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"       CUDA version: {torch.version.cuda}")
            print(f"       GPU: {torch.cuda.get_device_name(0)}")

    # Warp
    warp = check_module("warp")
    if warp is not None:
        print(f"       warp version: {warp.__version__}")

    # Common scientific / CV libs
    check_module("numpy")
    check_module("scipy")
    check_module("sklearn", "sklearn")
    check_module("cv2", "cv2")
    check_module("imageio")

    # 3D Gaussian Splatting submodules (installed in step 6)
    print("-" * 40)
    check_module("diff_gaussian_rasterization")
    check_module("simple_knn")

    print("-" * 40)
    print("Environment check finished.")


if __name__ == "__main__":
    main()
