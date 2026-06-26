# Cross-Scene Object Interaction Simulation Based on PhysGaussian

This repository contains the full pipeline for reproducing cross-scene object interaction simulations, including:

1. **Preprocessing** (`preprocessing/`): 3D Gaussian extraction, SAM2/GrabCut mask generation, and scene merging tools used to build the merged Gaussian model.
2. **Simulation** (`gs_simulation.py`, `utils/`, `config/`): MPM physics simulation and rendering on the merged Gaussian model.

## Directory Structure

```text
.
├── preprocessing/                    # Gaussian extraction & scene merging
│   ├── tools/                        # Python scripts for masks, pruning, merging
│   ├── scripts/                      # Environment and rendering helpers
│   ├── docs/                         # Chinese documentation
│   ├── metadata/                     # Small parameter JSONs
│   └── README_zh.md                  # Gaussian extraction & scene merging readme
├── gs_simulation.py                  # Main MPM simulation script
├── config/                           # MPM configs for metal/jelly/sand
├── utils/                            # Simulation utilities
├── data/                             # Model data
│   ├── model/
│   └── metadata/
├── gaussian-splatting/               # Gaussian splatting
├── mpm_solver_warp/                  # MPM solver
└── outputs/                          # Simulation outputs
```

## What Each Part Does

### Preprocessing (`preprocessing/`)

Used to generate the merged Gaussian model from raw data.

| Script                                    | Purpose                                                       |
| ----------------------------------------- | ------------------------------------------------------------- |
| `tools/make_grabcut_masks.py`           | Generate coarse masks as SAM2 prompt source                   |
| `tools/make_sam2_masks_from_prompts.py` | Generate high-quality multi-view masks with SAM2              |
| `tools/prune_gaussians_by_masks.py`     | Center-projection voting baseline to extract object Gaussians |
| `tools/merge_gaussian_scenes.py`        | Transform and merge object Gaussians into main scene          |
| `tools/export_colmap_cameras.py`        | Export COLMAP cameras to JSON/NPZ                             |

See `preprocessing/README_zh.md` and `preprocessing/docs/` for detailed Chinese documentation.

### Simulation

Run MPM physics on the merged model produced by preprocessing.

```bash
python gs_simulation.py \
  --model_path data/model/kitchen_plus_truck_stack_dozer_negy_s032 \
  --config config/kitchen_truck_metal_dbscan_rot180.json \
  --output_path outputs/kitchen_truck_metal \
  --render_img --output_ply
```

Replace the config filename with `kitchen_truck_jelly_dbscan_rot180.json` or `kitchen_truck_sand_dbscan_rot180.json` for the other materials.

## Simulation Demos

Three material simulations rendered from the same initial state.

|               Metal               |               Jelly               |              Sand              |
| :-------------------------------: | :-------------------------------: | :-----------------------------: |
| ![Metal demo](demos/metal_demo.gif) | ![Jelly demo](demos/jelly_demo.gif) | ![Sand demo](demos/sand_demo.gif) |

## Environment Setup

The following steps have been tested on Ubuntu 20.04/22.04 with CUDA 11.8. You need to install [Anaconda](https://www.anaconda.com/) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) first.

### 1. Clone the repository

```bash
git clone https://github.com/XzyBjs/PhysGaussian.git
cd PhysGaussian
```

### 2. Create and activate the conda environment

```bash
conda create -n PhysGS python=3.10 -y
conda activate PhysGS
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Install 3D Gaussian Splatting submodules

Enter the submodule directories and install the differentiable rasterizer and KNN acceleration library:

```bash
cd gaussian-splatting/submodules/diff-gaussian-rasterization
pip install .
cd ../simple-knn
pip install .
cd ../../..
```

### 5. Verify the environment

```bash
python verify_env.py
```

If the output shows that PyTorch CUDA is available, Warp is imported successfully, and both `diff_gaussian_rasterization` and `simple_knn` pass the check, you are ready to run the simulation.

### 6. Run the simulation

```bash
# Metal
python gs_simulation.py \
  --model_path data/model/kitchen_plus_truck_stack_dozer_negy_s032 \
  --config config/kitchen_truck_metal_dbscan_rot180.json \
  --output_path outputs/kitchen_truck_metal \
  --render_img --output_ply

# Jelly
python gs_simulation.py \
  --model_path data/model/kitchen_plus_truck_stack_dozer_negy_s032 \
  --config config/kitchen_truck_jelly_dbscan_rot180.json \
  --output_path outputs/kitchen_truck_jelly \
  --render_img --output_ply

# Sand
python gs_simulation.py \
  --model_path data/model/kitchen_plus_truck_stack_dozer_negy_s032 \
  --config config/kitchen_truck_sand_dbscan_rot180.json \
  --output_path outputs/kitchen_truck_sand \
  --render_img --output_ply
```

> **Note**: The preprocessing stage (generating the merged Gaussian model) uses a separate environment. To reproduce the preprocessing pipeline, please read `preprocessing/README_zh.md` and follow the steps in `scripts/env_gsseg.sh`.

## Model Data Download and Placement

### 1. Download the model data

| Item | Content                                                            |
| ---- | ------------------------------------------------------------------ |
| File | `kitchen_plus_truck_stack_dozer_negy_s032_model.tar.gz`          |
| Link | https://pan.sjtu.edu.cn/web/share/a2e23e480ddc6e4ac0ff8f815ba5f081 |
| Code | `dvhp`                                                           |

After downloading, you will get the archive:

```text
kitchen_plus_truck_stack_dozer_negy_s032_model.tar.gz
```

### 2. Extract to the target directory

Run in the project root:

```bash
mkdir -p data/model
tar -xzf kitchen_plus_truck_stack_dozer_negy_s032_model.tar.gz -C data/model/
```

After extraction, the structure should be:

```text
data/model/kitchen_plus_truck_stack_dozer_negy_s032/
├── point_cloud/
│   └── iteration_3000/
│       └── point_cloud.ply
├── cameras.json
├── cfg_args
└── exposure.json
```

### 3. Verify the path

```bash
ls data/model/kitchen_plus_truck_stack_dozer_negy_s032/point_cloud/iteration_3000/
```

If you see `point_cloud.ply`, you can run the simulation.
