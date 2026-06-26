# PhysGaussian 高斯提取与叠加代码

本分支 `part1` 整理了“从训练好的 3DGS 中提取物体高斯，并把一个物体高斯叠加到另一个场景中”的代码和中文说明。

当前分支不包含大模型、数据集、渲染图片、conda 环境或编译产物。大文件应放在外部存储，仓库里只保留脚本、文档和小型参数 JSON。

## 主要内容

```text
tools/make_grabcut_masks.py
tools/make_sam2_masks_from_prompts.py
tools/prune_gaussians_by_masks.py
tools/merge_gaussian_scenes.py
tools/export_colmap_cameras.py
```

核心流程：

```text
1. 用 GrabCut 生成粗 mask，作为 SAM2 prompt 来源。
2. 用 SAM2 生成高质量多视角目标 mask。
3. 用中心投影投票 baseline 从 3DGS 中过滤物体高斯。
4. 或用 GaussianCut 的结果作为更强的前景高斯。
5. 用 merge_gaussian_scenes.py 把 B 物体高斯变换并拼接到 A 主场景。
6. 输出 transformed object PLY、合并 PLY、transform JSON 和 3D bbox JSON。
```

## Truck 叠加推土机实验参数

最终记录在：

```text
metadata/kitchen_truck_overlay/transform_umeyama.json
metadata/kitchen_truck_overlay/truck_3d_box.json
```

主要参数：

```text
placement_mode = stack_on_top
stack_axis = y
stack_side = negative
gap = 0.05
scale = 0.32
yaw_deg = 0.0
object_keep_box_expansion = 1.4
q_low = 0.01
q_high = 0.99
```

其中 `truck_3d_box.json` 里的 `axis_aligned_bbox.sim_area` 格式为：

```text
[xmin, xmax, ymin, ymax, zmin, zmax]
```

后续仿真可以直接使用这个范围。

## 文档

```text
docs/gs-cut.md
docs/gaussian_object_extraction.md
docs/mask_pipeline_report.md
docs/kitchen_camera_parameters.md
docs/upload_code_inventory.md
```

这些文档说明了 baseline、SAM2 mask、GaussianCut、场景合并、相机读取和最终叠加参数。

## 环境

本地环境入口：

```bash
source scripts/env_gsseg.sh
```

可通过环境变量覆盖路径：

```bash
GSSEG_ROOT=/path/to/repo \
CONDA_ROOT=/path/to/miniconda3 \
CONDA_ENV_PREFIX=/path/to/env \
source scripts/env_gsseg.sh
```

这个脚本只影响当前 shell，不会修改整机 CUDA。
