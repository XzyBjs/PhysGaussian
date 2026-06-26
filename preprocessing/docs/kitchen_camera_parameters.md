# Kitchen 场景相机参数读取说明

## 原始文件在哪里

Kitchen 的 COLMAP 相机参数在：

```text
data/mipnerf360/kitchen/sparse/0/cameras.bin
data/mipnerf360/kitchen/sparse/0/images.bin
```

其中：

- `cameras.bin` 存相机内参，也就是 `fx, fy, cx, cy, width, height`。
- `images.bin` 存每张图片的外参，也就是 COLMAP 的 `qvec, tvec`。

这个场景共有 279 张注册图片，只有一个 PINHOLE 相机模型。原始 COLMAP 分辨率是 `3115 x 2078`。

## 已导出的可直接使用文件

我已经导出了两套版本：

```text
data/mipnerf360/kitchen/cameras_colmap_full.json
data/mipnerf360/kitchen/cameras_colmap_full.npz
```

这是原始 COLMAP 全分辨率参数，内参对应 `3115 x 2078`。

```text
data/mipnerf360/kitchen/cameras_images4.json
data/mipnerf360/kitchen/cameras_images4.npz
```

这是对应 `images_4` 的缩放参数，内参对应实际图片尺寸 `779 x 520`。如果同学要配合当前训练、mask 或渲染流程使用，优先用这一套。

## 坐标约定

导出的 `world_to_camera` 使用 COLMAP 约定：

```text
x_cam = R @ x_world + t
```

也就是说：

- `world_to_camera`：世界坐标到相机坐标。
- `camera_to_world`：相机坐标到世界坐标，是 `world_to_camera` 的逆。
- `camera_center_world`：相机中心在 3DGS/COLMAP 世界坐标里的位置。
- `qvec_colmap_wxyz`：COLMAP 四元数，顺序是 `[qw, qx, qy, qz]`。
- `K`：像素坐标下的内参矩阵，格式是：

```text
[[fx, 0,  cx],
 [0,  fy, cy],
 [0,  0,  1 ]]
```

第一张图 `DSCF0656.JPG` 的 `images_4` 参数示例：

```text
width, height = 779, 520
fx, fy = 808.1547066347795, 810.9817727429383
cx, cy = 389.50000000000006, 260.0
camera_center_world = [-3.504200, 1.911219, -0.731067]
```

## Python 读取方式

如果只是读取我导出的文件，可以这样：

```python
import json
import numpy as np

with open("data/mipnerf360/kitchen/cameras_images4.json", "r") as f:
    cameras = json.load(f)["cameras"]

cam0 = cameras[0]
K = np.array(cam0["K"])
w2c = np.array(cam0["world_to_camera"])
c2w = np.array(cam0["camera_to_world"])
center = np.array(cam0["camera_center_world"])
```

如果想用 NPZ：

```python
import numpy as np

data = np.load("data/mipnerf360/kitchen/cameras_images4.npz")

names = data["names"]
K = data["K"]
w2c = data["world_to_camera"]
c2w = data["camera_to_world"]
centers = data["camera_center_world"]
```

## 从 COLMAP 原始 bin 重新导出

脚本在：

```text
tools/export_colmap_cameras.py
```

重新导出 `images_4` 版本：

```bash
source scripts/env_gsseg.sh
python tools/export_colmap_cameras.py \
  --scene data/mipnerf360/kitchen \
  --images images_4 \
  --json-out data/mipnerf360/kitchen/cameras_images4.json \
  --npz-out data/mipnerf360/kitchen/cameras_images4.npz
```

重新导出原始全分辨率版本：

```bash
source scripts/env_gsseg.sh
python tools/export_colmap_cameras.py \
  --scene data/mipnerf360/kitchen \
  --json-out data/mipnerf360/kitchen/cameras_colmap_full.json \
  --npz-out data/mipnerf360/kitchen/cameras_colmap_full.npz
```

如果换成其他 COLMAP 场景，只需要把 `--scene` 改成对应场景目录即可。
