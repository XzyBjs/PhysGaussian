# 上传代码清单草案

目标仓库：`https://github.com/XzyBjs/PhysGuassian.git`

当前状态：只整理清单，不提交、不 push、不上传远端。

## 1. 建议上传的核心代码

这些是本次“物体高斯提取 + truck 叠加到推土机 + 渲染检查”直接用到的脚本。

```text
tools/make_grabcut_masks.py
```

用途：从 RGB 图像自动生成粗 mask，作为 SAM2 的 box prompt 来源。它不是最终分割方法，主要用于快速定位目标。

```text
tools/make_sam2_masks_from_prompts.py
```

用途：读取粗 mask，提取 box prompt，调用 SAM2 生成高质量多视角前景 mask，并可输出 overlay 预览和统计 JSON。

```text
tools/prune_gaussians_by_masks.py
```

用途：课程作业基线。把 3D Gaussian center 投影到多视角训练图里，根据 2D mask 做前景投票，过滤背景高斯。支持 COLMAP/Blender 相机、阈值、mask 形态学处理、DBSCAN 去浮点。

```text
tools/merge_gaussian_scenes.py
```

用途：把 B 物体高斯变换到 A 主场景中并拼接 PLY。当前支持：

```text
pca_scene
camera_ray
stack_on_top
placement_reference_ply
yaw_deg
stack_axis / stack_side
object_bbox_output
```

这次 truck 叠加到推土机用的就是这个脚本。

```text
tools/export_colmap_cameras.py
```

用途：把 COLMAP 的 `images.bin/cameras.bin` 导出成 JSON/NPZ，方便解释渲染视角、相机内外参和编号对应关系。

## 2. 建议上传的环境/运行入口

```text
scripts/env_gsseg.sh
```

用途：本地 3DGS/SAM2/GaussianCut 实验环境入口。上传前建议把硬编码路径改成更通用的变量写法，例如：

```bash
ROOT="${GSSEG_ROOT:-$(pwd)}"
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-${ROOT}/.conda/gsseg_full}"
```

不要把 `.conda/` 环境目录上传。

## 3. 建议上传的中文文档

```text
docs/gs-cut.md
```

用途：解释 baseline 和 GaussianCut 的流程，适合给课程报告或复现者读。

```text
docs/gaussian_object_extraction.md
```

用途：完整实验记录，包括 3DGS 训练、GrabCut/SAM2 mask、中心投影基线、GaussianCut、场景合并、camera-ray/stack-on-top 放置等。

```text
docs/mask_pipeline_report.md
```

用途：专门解释 mask 怎么得到、为什么 SAM2 比 GrabCut 好、SAM2 mask 如何进入 baseline/GaussianCut。

```text
docs/kitchen_camera_parameters.md
```

用途：解释 kitchen 场景 COLMAP 相机参数导出、渲染编号和原图文件名对应关系。

## 4. 小型 metadata 可以上传

如果希望仓库里保留最终 truck 叠加实验的参数，可以上传这些小 JSON；它们不是大模型。

```text
models/kitchen_plus_truck_stack_dozer_negy_s032/transform_umeyama.json
models/kitchen_plus_truck_stack_dozer_negy_s032/truck_3d_box.json
```

建议上传时移动到更清楚的位置，例如：

```text
metadata/kitchen_truck_overlay/transform_umeyama.json
metadata/kitchen_truck_overlay/truck_3d_box.json
```

其中 `truck_3d_box.json` 里的 `axis_aligned_bbox.sim_area` 可以直接给仿真脚本使用，格式是：

```text
[xmin, xmax, ymin, ymax, zmin, zmax]
```

## 5. 可选上传的渲染复现脚本

交付包里已有两个小脚本，适合整理后放入仓库：

```text
deliverables/kitchen_truck_overlay_render_bundle/scripts/render_overlay.sh
deliverables/kitchen_truck_overlay_render_bundle/scripts/print_camera_order.py
```

建议上传前改成通用路径版本，不要依赖 `deliverables/` 目录结构，也不要默认指向个人绝对路径。

可整理成：

```text
scripts/render_overlay.sh
scripts/print_camera_order.py
```

## 6. 可选上传的兼容性补丁

这些不是高斯提取/叠加的核心逻辑，但本机实验中为了兼容环境做过修改，可以视目标仓库情况决定是否上传。

```text
gaussian-splatting/train.py
```

修改点：`torch.load(checkpoint, weights_only=False)`，用于兼容新版 PyTorch 对 checkpoint 反序列化的默认行为变化。

```text
mpm_solver_warp/engine_utils.py
```

修改点：把 `h5py` 改成仅在 `save_to_h5=True` 时按需导入，避免只输出 PLY 时因为没装 h5py 直接失败。

```text
particle_filling/filling.py
```

修改点：把 `mcubes` 改成按需使用；只有 `smooth=True` 时才要求 PyMCubes。

```text
.gitignore
```

建议保留忽略规则：

```text
.conda/
third_party/
models/
data/
*.ply
*.pyc
*.png
*.jpg
logs/
```

## 7. 不建议上传的内容

这些内容体积大、可再生成，或者是本机环境产物，不适合直接放进 GitHub。

```text
.conda/
third_party/
models/
data/
logs/
deliverables/*.tar.gz
kitchen.tar
gaussian-splatting.zip
*.ply
*.pt
*.pth
*.png
*.jpg
__pycache__/
*.pyc
*.so
```

特别注意：

```text
deliverables/kitchen_truck_overlay_render_bundle/
```

这个目录是接近 1GB 的完整交付包，里面包含 kitchen 图像、合并后 PLY、预览图、3DGS 副本和编译产物。它适合离线打包交付，不适合直接上传 GitHub。

## 8. 建议整理后的仓库结构

上传到 `PhysGuassian.git` 时，建议形成这样的结构：

```text
tools/
  make_grabcut_masks.py
  make_sam2_masks_from_prompts.py
  prune_gaussians_by_masks.py
  merge_gaussian_scenes.py
  export_colmap_cameras.py

scripts/
  env_gsseg.sh
  render_overlay.sh              # 可选，需先通用化路径
  print_camera_order.py           # 可选，需先通用化路径

docs/
  gs-cut.md
  gaussian_object_extraction.md
  mask_pipeline_report.md
  kitchen_camera_parameters.md
  upload_code_inventory.md

metadata/
  kitchen_truck_overlay/
    transform_umeyama.json        # 可选
    truck_3d_box.json             # 可选
```

## 9. 最终叠加实验参数摘要

最终 truck 叠加推土机使用：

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

核心输出点云是：

```text
models/kitchen_plus_truck_stack_dozer_negy_s032/point_cloud/iteration_3000/point_cloud.ply
```

但这个 PLY 不建议上传 GitHub。仓库中只保留生成它的脚本和参数 JSON。
