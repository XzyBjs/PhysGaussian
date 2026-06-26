# 3DGS 物体高斯提取实验记录

目标：比较几种从已训练 3DGS 模型中只提取目标物体 Gaussians 的做法，后续可用于 PhysGaussian 仿真或课程报告中的方法对比。

## 当前建议

课程作业建议按下面顺序推进：

1. 基线方法：2D mask -> 高斯中心多视角投票 -> 裁剪 `point_cloud.ply`。
2. 更强对比：FlashSplat 的渲染贡献投票，用同一组 mask 和同一个已训练 3DGS 模型。
3. 交互式对比：GaussianCut graph cut，用一个或多个用户 mask/prompt 做物体选择。

基线方法已经实现为 `tools/prune_gaussians_by_masks.py`。它只把 Gaussian center 投影回 COLMAP 相机，不需要 CUDA，因此最稳，也最适合作业主线。

## 环境

统一从仓库内环境进入：

```bash
source scripts/env_gsseg.sh
```

这个环境是仓库局部的，位于：

```text
.conda/gsseg_full
```

`scripts/env_gsseg.sh` 只影响当前 shell。它不会修改系统 profile，也不会替换机器全局 CUDA。实验中不要安装或覆盖 `/usr/local/cuda`。

常用检查：

```bash
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
PY
```

训练 3DGS、渲染和 GaussianCut/FlashSplat 这类 renderer-based 方法需要 GPU。如果 `torch.cuda.is_available()` 是 `False`，当前 shell 只能做 CPU 侧准备和中心投影基线。

当前 workspace 的 CUDA 状态：

```text
source scripts/env_gsseg.sh 之前：
/usr/local/cuda-12.8/bin/nvcc

source scripts/env_gsseg.sh 之后：
.conda/gsseg_full/bin/nvcc
CUDA 11.8, V11.8.89
```

默认 sandbox 内的 import 检查：

```text
torch 2.7.1+cu118
torchvision 0.22.1+cu118
numpy 1.26.4
scipy 1.12.0
sklearn 1.3.2
opencv 4.9.0
3DGS diff_gaussian_rasterization import: ok
3DGS simple_knn import: ok
torch.cuda.is_available(): false, 因为 sandbox 不能初始化 NVML
```

在 sandbox 外做只读 GPU 检查时可以看到机器 GPU：

```text
8 x NVIDIA A800-SXM4-80GB
Driver 525.60.13
PyTorch CUDA check inside .conda/gsseg_full: torch.cuda.is_available() == true
```

FlashSplat 和 GaussianCut 都有自定义 CUDA renderer 扩展。编译这些扩展时只在 `.conda/gsseg_full` 中进行，不需要安装整机 CUDA toolkit。

## 数据集

当前使用官方 3DGS Tanks&Temples/Deep Blending COLMAP 数据包：

```text
https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
```

下载位置：

```text
data/downloads/tandt_db.zip
```

解压后先选一个场景作为所有方法的共同输入。当前 smoke test 场景是：

```text
data/tandt_db/tandt/truck
```

用于验证的 quick 3DGS 模型训练了 3,000 iterations：

```bash
source scripts/env_gsseg.sh
cd gaussian-splatting
python train.py \
  -s ../data/tandt_db/tandt/truck \
  -m ../models/truck_3dgs_quick \
  --iterations 3000 \
  --save_iterations 3000 \
  --checkpoint_iterations 3000 \
  --data_device cpu \
  --quiet
```

训练结果：

```text
models/truck_3dgs_quick/point_cloud/iteration_3000/point_cloud.ply
1,047,082 Gaussians
```

当前保留了两套 mask。第一套是 GrabCut 快速生成的 bootstrap mask，主要用于验证 pipeline、给 SAM2 一个目标位置提示：

```bash
python tools/make_grabcut_masks.py \
  --image_dir data/tandt_db/tandt/truck/images \
  --output_dir data/tandt_db/tandt/truck/masks_grabcut512 \
  --rect 0.04,0.10,0.90,0.92 \
  --iterations 3 \
  --max_size 512 \
  --close 4 \
  --open 1
```

这批 GrabCut mask 足够验证 pipeline，但边界和孔洞不理想，容易把道路、隔离栏、桌椅等背景也包含进前景。

第二套是 SAM2 生成的高质量 mask。这里没有直接把 GrabCut 当最终 mask，而是只用 GrabCut 的粗区域给 SAM2 生成 box prompt，让 SAM2 自己重新预测物体边界：

```bash
python tools/make_sam2_masks_from_prompts.py \
  --image_dir data/tandt_db/tandt/truck/images \
  --prompt_mask_dir data/tandt_db/tandt/truck/masks_grabcut512 \
  --output_dir data/tandt_db/tandt/truck/masks_sam2_l_box \
  --checkpoint models/sam2/sam2.1_hiera_large.pt \
  --preview_dir data/tandt_db/tandt/truck/masks_sam2_l_box_preview \
  --stats_output data/tandt_db/tandt/truck/masks_sam2_l_box_stats.json \
  --positive_points 0 \
  --negative_points 0
```

相关路径：

```text
third_party/sam2
models/sam2/sam2.1_hiera_large.pt
tools/make_sam2_masks_from_prompts.py
data/tandt_db/tandt/truck/masks_sam2_l_box
data/tandt_db/tandt/truck/masks_sam2_l_box_preview
data/tandt_db/tandt/truck/masks_sam2_l_box_stats.json
```

SAM2 mask 统计：

```text
used images: 251 / 251
mean IoU with GrabCut prompt: 0.6907
mean area ratio to GrabCut prompt: 0.9660
mean SAM2 score: 0.8182
min / max IoU with prompt: 0.3772 / 0.9538
```

这里的 IoU 只是说明 SAM2 和粗 prompt 的差异，不是物体分割的真实精度。定性看，SAM2 的车身外轮廓比 GrabCut 干净，边界更贴合车厢和车头；不足是黑色轮胎、底盘阴影这类低纹理区域偶尔会被切得偏保守。

## 数据目录

单个场景建议保持 3DGS 风格目录：

```text
data/<scene>/
  images/ or input/
  sparse/0/
    cameras.bin or cameras.txt
    images.bin or images.txt
  masks/
    same_name_as_image.png

models/<scene>/
  cfg_args
  point_cloud/iteration_<N>/point_cloud.ply
```

`masks/` 目录存目标物体的二值前景 mask。文件名可以和训练图完整同名，也可以只用同 stem 的 `.png`。

## 基线：中心投影投票裁剪

运行示例：

```bash
source scripts/env_gsseg.sh

python tools/prune_gaussians_by_masks.py \
  --ply models/<scene>/point_cloud/iteration_30000/point_cloud.ply \
  --source data/<scene> \
  --mask_dir data/<scene>/masks \
  --output_ply models/<scene>_object/point_cloud/iteration_30000/point_cloud.ply \
  --threshold 0.5 \
  --min_valid_views 3 \
  --stats_output models/<scene>_object/prune_stats.json \
  --score_output models/<scene>_object/foreground_scores.npy
```

建议扫这些阈值：

```text
0.35 or 0.40: 更完整保留物体边界，但更容易留背景
0.50: 相对平衡
0.70: 更保守地去背景，但容易切掉细小或暗色结构
```

可选的 3D 聚类清理：

```bash
python tools/prune_gaussians_by_masks.py ... --dbscan_eps 0.05 --dbscan_min_samples 8
```

`--dbscan_eps` 需要按场景尺度调整。它会只保留 surviving Gaussians 中最大的 DBSCAN 簇，适合删除零散 floaters。

当前 truck 场景结果，使用 80 个训练视角：

```text
GrabCut, threshold 0.50: kept 365,615 / 1,047,082 Gaussians
GrabCut, threshold 0.70: kept 200,359 / 1,047,082 Gaussians
SAM2,    threshold 0.50: kept 296,310 / 1,047,082 Gaussians
SAM2,    threshold 0.70: kept 215,100 / 1,047,082 Gaussians
```

渲染输出：

```text
models/truck_3dgs_quick/train/ours_3000/renders/00000.png
models/truck_object_baseline_t05/train/ours_3000/renders/00000.png
models/truck_object_baseline_t07/train/ours_3000/renders/00000.png
models/truck_object_sam2_t05/train/ours_3000/renders/00000.png
models/truck_object_sam2_t07/train/ours_3000/renders/00000.png
```

定性结果：

```text
GrabCut threshold=0.50: 车身更完整，但粗 mask 内仍有明显背景残留
GrabCut threshold=0.70: 背景少一些，但轮子、底盘等细小或暗色部分开始缺失
SAM2 threshold=0.50: 左侧道路、隔离栏等背景残留明显减少，车身主体保持完整
SAM2 threshold=0.70: 背景进一步减少，轮子和底盘比 GrabCut threshold=0.70 更完整
```

结论：中心投影投票的工程成本最低，已经能作为课程作业主方法。SAM2 mask 比 GrabCut 更适合作为输入，因为它不是简单多保留高斯，而是让背景投票变少、物体边界投票更稳定。报告中可以把它解释成 “2D mask lift 到 3D Gaussian subset”。

## GaussianCut

官方代码需要：

1. 预训练好的官方 3DGS 模型。
2. 数据集目录中的训练图。
3. Segment-and-Track-Anything 或兼容来源产生的 multi-view masks。
4. 场景对应的 shell config。

GaussianCut 更适合作为交互式物体选择或 graph cut refinement 对照，因为它会先用 mask 做 coarse splatting，再在 Gaussian 图上做 graph cut。

它的大致流程是：

```text
1. 用多视角 2D mask 在 renderer 里给 Gaussians 累积前景/背景证据。
2. 根据这些证据先得到一个 coarse source/sink 划分。
3. 把 Gaussians 建成图：相邻、颜色/空间相近的高斯之间连边。
4. 把 mask 证据作为 terminal 边，把相邻关系作为 pairwise 边。
5. 用 maxflow/mincut 解 graph cut，得到最终前景 source Gaussians。
6. 用最终 source Gaussians 渲染检查，即 fine_gc 可视化。
```

当前 truck 状态：

```text
third_party/gaussiancut: 已克隆
PyMaxflow: 已安装到 .conda/gsseg_full
modified diff-gaussian-rasterization: 已在 .conda/gsseg_full 中编译成功
```

构建注意：

1. 克隆下来的 GaussianCut rasterizer 缺少 header-only `glm` 依赖。已从官方 3DGS rasterizer 复制到 ignored third-party checkout。
2. GaussianCut rasterizer 的 `setup.py` 默认带 nvcc debug flags。为了正常构建和运行，已在本地 third-party checkout 里去掉 `-g -G`。
3. `scripts/env_gsseg.sh` 默认把官方 3DGS 放在 `PYTHONPATH` 前面。跑 GaussianCut 时需要显式把它的 modified rasterizer 插到最前面：

```bash
export PYTHONPATH="$PWD/third_party/gaussiancut/gaussian-splatting/submodules/diff-gaussian-rasterization:$PYTHONPATH"
```

20-view truck 测试命令：

```bash
source scripts/env_gsseg.sh
export PYTHONPATH="$PWD/third_party/gaussiancut/gaussian-splatting/submodules/diff-gaussian-rasterization:$PYTHONPATH"
cd third_party/gaussiancut

python gaussian-splatting/segment_render.py \
  -s ../../data/tandt_db/tandt/truck \
  -m ../../models/truck_3dgs_quick \
  --iteration 3000 \
  --scene_path ../../data/tandt_db/tandt/truck_gaussiancut_gc20 \
  --identifier truck_gc20 \
  --mask_type multiview \
  --foreground_threshold 0.7 \
  --select_images 000001 \
  --skip_test \
  --data_device cpu
```

为了让 1M 级高斯的 graph cut 在测试中可控，当前本地 third-party checkout 把 graph-cut 默认值调小为：

```text
num_edges = 3
terminal_clusters_source = 3
terminal_clusters_sink = 3
```

几个输出目录的含义：

```text
graphcut_truck_gc20:
  graph cut 的核心输出目录。
  gaussians_source_multiview.ply 是 coarse 阶段的前景高斯。
  gaussians_source.ply 是 graph cut 后的最终前景高斯，也就是最终要拿走的 PLY。

coarse_truck_gc20:
  用 coarse source Gaussians 渲染出来的诊断结果。
  它用于看初始 mask/splatting 证据是否合理，不是最终物体模型。

fine_gc_truck_gc20:
  用 graph cut 后的最终 source Gaussians 渲染出来的诊断结果。
  select/renders/*.png 是最终前景高斯的渲染图。
  select/masks/*.png 是最终前景高斯渲染出来的 mask。
  注意：fine_gc 目录主要存可视化，最终 PLY 仍在 graphcut_truck_gc20/gaussians_source.ply。
```

实测结果：

```text
GrabCut 20 views:
  coarse source: 147,950 / 1,047,082 Gaussians
  graph cut foreground: 150,812 / 1,047,082 Gaussians
  graph construction/maxflow loop: about 70 seconds

SAM2 20 views:
  coarse source: 158,493 / 1,047,082 Gaussians
  graph cut foreground: 177,924 / 1,047,082 Gaussians
  maxflow value: 316,565.21
```

输出文件：

```text
models/truck_3dgs_quick/graphcut_truck_gc20/gaussians_source_multiview.ply
models/truck_3dgs_quick/graphcut_truck_gc20/gaussians_source.ply
models/truck_3dgs_quick/coarse_truck_gc20/select/renders/000001.png
models/truck_3dgs_quick/fine_gc_truck_gc20/select/renders/000001.png
models/truck_3dgs_quick/fine_gc_truck_gc20/select/masks/000001.png

models/truck_3dgs_quick/graphcut_truck_gc20_sam2/gaussians_source_multiview.ply
models/truck_3dgs_quick/graphcut_truck_gc20_sam2/gaussians_source.ply
models/truck_3dgs_quick/coarse_truck_gc20_sam2/select/renders/000001.png
models/truck_3dgs_quick/fine_gc_truck_gc20_sam2/select/renders/000001.png
models/truck_3dgs_quick/fine_gc_truck_gc20_sam2/select/masks/000001.png
```

定性结果：

```text
GaussianCut 比中心投影基线去背景更激进。
在当前 20-view GrabCut 粗 mask 下，它也会切掉一些轮子、底盘等细小或暗色结构。
换成 SAM2 mask 后，GaussianCut 的结果明显更完整，车头、轮子、底盘没有被 GrabCut 版本切得那么狠。
SAM2 版本仍然有少量暗色 halo 或远处残留，原因可能是 quick 3DGS 只训练了 3,000 iterations，并且当前只用了 20 个 mask 视角。
```

结论：GaussianCut 在当前环境里已经能跑通完整流程，可以作为“直接处理 3D Gaussians + graph cut”的方法对照。高质量 mask 对 GaussianCut 的帮助很明显，尤其是避免 graph cut 把真实物体暗部当背景切掉。

## FlashSplat

FlashSplat 更接近“渲染贡献投票版”的基线：它累积每个 Gaussian 对 2D mask 区域的贡献，再给 Gaussian 分配前景/背景标签。它的发布 README 比较简略，因此实际运行时要预期一些代码适配。

理论流程：

1. 使用同一个已训练 3DGS 模型和同一组 masks。
2. 确认 FlashSplat 自定义 rasterizer extension 能在本地 CUDA/PyTorch 环境中编译。
3. 跑 `colormask.py` 或 object-removal 脚本，和基线结果比较渲染效果。

当前 truck 状态：

```text
third_party/FlashSplat: 已克隆
flashsplat-rasterization: 已在 .conda/gsseg_full 中编译并 import 成功
colormask.py --help: works
```

真实 truck 运行命令：

```bash
source scripts/env_gsseg.sh
cd third_party/FlashSplat
CUDA_LAUNCH_BLOCKING=1 python colormask.py \
  -s ../../data/tandt_db/tandt/truck \
  -m ../../models/truck_3dgs_quick \
  --iteration 3000 \
  --skip_test \
  --object_path masks_grabcut512 \
  --slackness 0.7 \
  --view_num 20 \
  --obj_num 1 \
  --quiet
```

当前失败信息：

```text
RuntimeError: CUDA error: an illegal memory access was encountered
third_party/FlashSplat/gaussian_renderer/__init__.py, after the FlashSplat rasterizer call
```

已额外尝试把 mask 转成 0/1 instance-id PNG，并用 `--obj_num 2` 运行，仍然在同一位置失败。因此这不是简单的 0/255 二值 mask 编码问题。

可能原因：

```text
FlashSplat kernel 对输入 shape/layout 有上游假设
当前 PyTorch/CUDA 组合和 FlashSplat 发布环境不完全匹配
custom CUDA kernel 内部存在越界，需要 device-side assertions 或更小 case 继续 debug
```

当前结论：

```text
FlashSplat: build passes, runtime blocked
```

也就是说，FlashSplat 可以作为报告里的相关工作和计划对照，但当前工作区还没有得到可用分割结果。若要继续复现，应优先复现论文/仓库推荐环境，或直接 debug `flashsplat-rasterization` 的 CUDA kernel。

## 最小评估指标

每个方法至少记录：

```text
kept Gaussians / original Gaussians
object-only rendered views
visible background residue
object boundary holes
segmentation runtime
是否需要交互式 prompt
是否需要改 renderer 或编译 custom CUDA extension
```

报告中建议展示同一视角：

```text
original 3DGS | center-voting baseline | GaussianCut | FlashSplat, if fixed
```

## 两个场景合并

目标：把一个主场景 A 的 Gaussians 和一个物体/场景 B 的 Gaussians 放到同一个 3DGS 模型里。当前测试使用：

```text
A 主场景: data/tandt_db/tandt/train
B 物体: models/truck_3dgs_quick/graphcut_truck_gc20_sam2/gaussians_source.ply
```

A 主场景已单独训练并保存：

```text
models/train_3dgs_quick/point_cloud/iteration_3000/point_cloud.ply
models/sceneA_train_original/point_cloud/iteration_3000/point_cloud.ply
```

其中 `sceneA_train_original` 是给手动实验用的 A 场景原始副本，不包含 truck。

合并脚本：

```text
tools/merge_gaussian_scenes.py
```

它做的事情是：

```text
1. 读取 A 主场景 PLY 和 B 物体 PLY。
2. 对 B 的 Gaussian center 做 robust PCA bbox，估计物体长宽高和主方向。
3. 在 A 中自动生成一个目标 bbox。
4. 如果设置了 `--yaw_deg`，先让 A 目标 bbox 在自身竖直轴上额外旋转这个角度；这样 B 的位置不变，只改变朝向。
5. 用 B bbox 的 8 个角点和 A 目标 bbox 的 8 个角点跑 Umeyama，相当于求:
   X_A = s * R * X_B + t
6. 对 B 的 Gaussian 参数做变换:
   xyz:      s * R * xyz + t
   scale_i:  scale_i + log(s)
   rot_i:    q_R * q_old
7. 把变换后的 B 和 A 的 vertex 结构数组拼接，输出新的 point_cloud.ply。
```

试过两种自动放置方式：

```text
pca_scene:
  完全根据 A/B 的 PCA bbox 自动放置。
  优点是不用选视角。
  缺点是两个无对应场景时，物体可能不在主要相机视野里。

camera_ray:
  选择 A 的一个训练视角和图像上的目标位置，用 A 场景投影深度估计一个 3D 落点。
  然后仍然用 Umeyama 把 B 的 bbox 变到这个目标 bbox。
  这版更适合“想把物体放到某张图里某个位置”的实验。
  `--yaw_deg` 会绕目标位置的 up 轴旋转 B，适合调车头朝向。
```

当前推荐使用 camera-ray 版本：

```bash
python tools/merge_gaussian_scenes.py \
  --placement_mode camera_ray \
  --main_source data/tandt_db/tandt/train \
  --main_ply models/train_3dgs_quick/point_cloud/iteration_3000/point_cloud.ply \
  --object_ply models/truck_3dgs_quick/graphcut_truck_gc20_sam2/gaussians_source.ply \
  --output_ply models/train_plus_truck_camera_ray/point_cloud/iteration_3000/point_cloud.ply \
  --transformed_object_ply models/train_plus_truck_camera_ray_object_only/point_cloud/iteration_3000/point_cloud.ply \
  --transform_output models/train_plus_truck_camera_ray/transform_umeyama.json \
  --view_name 00001.jpg \
  --target_uv 0.78,0.72 \
  --depth_window_frac 0.07 \
  --depth_quantile 0.35 \
  --scale 1.0 \
  --yaw_deg 0.0 \
  --object_keep_box_expansion 1.4
```

方向调整：

```text
--yaw_deg 0.0    保持当前方向。
--yaw_deg 90.0   绕目标竖直轴转 90 度。
--yaw_deg -90.0  反方向转 90 度。
--yaw_deg 180.0  掉头。
```

对 `camera_ray` 来说，`target_uv` 决定 truck 放在图像里的位置，`depth_quantile` 决定沿相机射线的深度，`scale` 决定大小，`yaw_deg` 只调方向。

输出：

```text
models/train_plus_truck_camera_ray/point_cloud/iteration_3000/point_cloud.ply
models/train_plus_truck_camera_ray/transform_umeyama.json
models/train_plus_truck_camera_ray/train/ours_3000/renders/00000.png

models/train_plus_truck_camera_ray_object_only/point_cloud/iteration_3000/point_cloud.ply
models/train_plus_truck_camera_ray_object_only/train/ours_3000/renders/00000.png
```

当前数量：

```text
A main scene: 468,549 Gaussians
B truck before extra bbox filter: 177,924 Gaussians
B truck after extra bbox filter: 174,255 Gaussians
A+B merged: 642,804 Gaussians
```

当前效果：

```text
camera-ray 版本能把 truck 放进 train 场景的目标视角中。
合并本身已经跑通，A 相机可直接渲染 A+B。
缺点是 truck object 仍带有少量原 truck 场景的地面/残影，说明后续还要继续清理 B 物体高斯，或者在合并前做更严格的 3D bbox/DBSCAN/alpha 裁剪。
```

## 当前结论

目前最稳的课程作业路线：

```text
1. 用 SAM2 得到每张训练图的目标 mask
2. 用 tools/prune_gaussians_by_masks.py 做多视角中心投影投票
3. 扫 threshold 0.35, 0.50, 0.70
4. 可选 DBSCAN 只保留最大 3D 簇
5. 渲染 object-only 结果并和 GaussianCut 对比
```

实验现状：

```text
center-voting baseline: 已跑通，工程最稳；SAM2 mask 明显优于 GrabCut mask
GaussianCut: 已跑通完整 coarse + graph cut；SAM2 mask 比 GrabCut mask 更完整
FlashSplat: 编译成功，但运行时 CUDA kernel illegal memory access
```

当前结论是：换成 SAM2 mask 后，基线和 GaussianCut 都变好。基线方法更稳、更好解释；GaussianCut 去背景更强，但对 mask 质量和 graph 参数更敏感。课程报告里建议把 SAM2 + 中心投影投票作为主方法，把 SAM2 + GaussianCut 作为更强但工程更复杂的对照。
