# 基于PhysGaussian的不同场景物体交互模拟

本仓库包含复现跨场景交互仿真的完整流程，包括：

1. **预处理阶段** (`preprocessing/`)：3D 高斯提取、SAM2/GrabCut mask 生成、场景合并等，用于构建合并后的高斯模型。
2. **仿真阶段** (`gs_simulation.py`, `utils/`, `config/`)：在合并后的高斯模型上运行 MPM 物理仿真并渲染。

## 目录结构

```text
.
├── preprocessing/                    # 高斯提取与场景合并
│   ├── tools/                        # 用于 mask、裁剪、合并的 Python 脚本
│   ├── scripts/                      # 环境与渲染辅助脚本
│   ├── docs/                         # 中文文档
│   ├── metadata/                     # 小型参数 JSON
│   └── README_zh.md                  # 高斯提取与场景合并说明
├── gs_simulation.py                  # MPM 仿真主脚本
├── config/                           # 金属/果冻/沙子三种材质的 MPM 配置
├── utils/                            # 仿真工具函数
├── data/                             # 模型数据
│   ├── model/
│   └── metadata/
├── gaussian-splatting/               # 高斯泼溅
├── mpm_solver_warp/                  # MPM 仿真器
└── outputs/                          # 仿真输出
```

## 各部分功能

### 预处理阶段 (`preprocessing/`)

用于从原始数据生成合并后的高斯模型。

| 脚本 | 用途 |
|------|------|
| `tools/make_grabcut_masks.py` | 生成粗 mask，作为 SAM2 的 prompt 来源 |
| `tools/make_sam2_masks_from_prompts.py` | 使用 SAM2 生成高质量多视角 mask |
| `tools/prune_gaussians_by_masks.py` | 中心投影投票基线，提取物体高斯 |
| `tools/merge_gaussian_scenes.py` | 将物体高斯变换并合并到主场景中 |
| `tools/export_colmap_cameras.py` | 将 COLMAP 相机导出为 JSON/NPZ |

详细中文文档请见 `preprocessing/README_zh.md` 和 `preprocessing/docs/`。

### 仿真阶段

在预处理生成的合并模型上运行 MPM 物理仿真。

```bash
python gs_simulation.py \
  --model_path data/model/kitchen_plus_truck_stack_dozer_negy_s032 \
  --config config/kitchen_truck_metal_dbscan_rot180.json \
  --output_path outputs/kitchen_truck_metal \
  --render_img --output_ply
```

将配置文件名替换为 `kitchen_truck_jelly_dbscan_rot180.json` 或 `kitchen_truck_sand_dbscan_rot180.json` 即可运行另外两种材质。

## 仿真演示

三种材质从相同初始状态开始的仿真渲染。

| Metal | Jelly | Sand |
|:-----:|:-----:|:----:|
| ![Metal demo](demos/metal_demo.gif) | ![Jelly demo](demos/jelly_demo.gif) | ![Sand demo](demos/sand_demo.gif) |

## 环境配置

以下步骤在 Ubuntu 20.04/22.04 + CUDA 11.8 环境下测试通过。需要预先安装 [Anaconda](https://www.anaconda.com/) 或 [Miniconda](https://docs.conda.io/en/latest/miniconda.html)。

### 1. 克隆仓库

```bash
git clone https://github.com/XzyBjs/PhysGaussian.git
cd PhysGaussian
```

### 2. 创建并激活 conda 环境

```bash
conda create -n PhysGS python=3.10 -y
conda activate PhysGS
```

### 3. 安装 Python 依赖

```bash
pip install -r requirements.txt
```

### 4. 安装 3D Gaussian Splatting 子模块

进入子模块目录并安装可微渲染器和 KNN 加速库：

```bash
cd gaussian-splatting/submodules/diff-gaussian-rasterization
pip install .
cd ../simple-knn
pip install .
cd ../../..
```

### 5. 验证环境

```bash
python verify_env.py
```

如果输出显示 PyTorch 已启用 CUDA、Warp 导入成功，且 `diff_gaussian_rasterization` 与 `simple_knn` 检查通过，即可运行仿真。

### 6. 运行仿真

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

> **注意**：预处理阶段（生成 kitchen+truck 合并高斯模型）使用另一套环境。如需复现预处理流程，请阅读 `preprocessing/README_zh.md` 并按其中 `scripts/env_gsseg.sh` 的步骤配置。

## 模型数据下载与放置


### 1. 下载模型数据

| 项目 | 内容 |
|------|------|
| 文件 | `kitchen_plus_truck_stack_dozer_negy_s032_model.tar.gz` |
| 链接 | https://pan.sjtu.edu.cn/web/share/a2e23e480ddc6e4ac0ff8f815ba5f081 |
| 提取码 | `dvhp` |

下载后得到压缩包：

```text
kitchen_plus_truck_stack_dozer_negy_s032_model.tar.gz
```

### 2. 解压到指定目录

在项目根目录执行：

```bash
mkdir -p data/model
tar -xzf kitchen_plus_truck_stack_dozer_negy_s032_model.tar.gz -C data/model/
```

解压后应形成如下结构：

```text
data/model/kitchen_plus_truck_stack_dozer_negy_s032/
├── point_cloud/
│   └── iteration_3000/
│       └── point_cloud.ply
├── cameras.json
├── cfg_args
└── exposure.json
```

### 3. 验证路径

```bash
ls data/model/kitchen_plus_truck_stack_dozer_negy_s032/point_cloud/iteration_3000/
```

如果看到 `point_cloud.ply`，即可运行仿真。

