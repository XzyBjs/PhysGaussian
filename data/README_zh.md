# Kitchen + Truck 叠加场景渲染包

这个包用于复现已经叠加好的 3DGS 场景：A 是 kitchen 里的黄色推土机小车场景，B 是提取后的 truck，高斯已经被变换到推土机正上方。

## 目录说明

```text
code/gaussian-splatting/
  3DGS 渲染代码副本。

data/kitchen/
  kitchen 原始训练视角数据。
  sparse/0/images.bin 是 COLMAP 外参。
  sparse/0/cameras.bin 是 COLMAP 内参。
  images_4/ 是 279 张训练图，渲染时用于读取图像尺寸和保存 GT。

model/kitchen_plus_truck_stack_dozer_negy_s032/
  叠加后的 3DGS 模型目录。
  point_cloud/iteration_3000/point_cloud.ply 是真正被渲染的 A+B 合并点云。

metadata/
  transform_umeyama.json 记录 truck 从原坐标系变换到 kitchen 坐标系的相似变换。
  truck_3d_box.json 记录叠加后 truck 的 3D box。

preview/
  expected_00000.png 是已验证的第一张渲染效果图。

scripts/
  render_overlay.sh 一键渲染入口。
  print_camera_order.py 查看渲染编号和原图文件名的对应关系。
```

## 如何渲染

在本目录下运行：

```bash
bash scripts/render_overlay.sh
```

如果默认 `python` 不是配置好的 3DGS 环境，可以显式指定：

```bash
PYTHON_BIN=/mnt/afs/Metis/yhsun/SketchCG-ML/.conda/gsseg_full/bin/python \
  bash scripts/render_overlay.sh
```

渲染输出会写到：

```text
model/kitchen_plus_truck_stack_dozer_negy_s032/train/ours_3000/renders
```

第一张渲染图应该接近：

```text
preview/expected_00000.png
```

## 渲染使用的点云和相机

渲染使用的点云是：

```text
model/kitchen_plus_truck_stack_dozer_negy_s032/point_cloud/iteration_3000/point_cloud.ply
```

它是原始 kitchen 3DGS 高斯和变换后的 truck 高斯拼接得到的 A+B 点云，不是原始 kitchen 点云，也不是单独 truck 点云。

渲染视角来自：

```text
data/kitchen/sparse/0/images.bin
data/kitchen/sparse/0/cameras.bin
```

这些是 kitchen 原始 COLMAP 相机。渲染编号按图像名排序，例如：

```text
00000.png -> DSCF0656.JPG
00001.png -> DSCF0657.JPG
00002.png -> DSCF0658.JPG
```

完整对应关系可以运行：

```bash
python scripts/print_camera_order.py
```

## Truck 3D Box

叠加后的 truck 共有 198503 个 Gaussians。

后续仿真常用的 axis-aligned box 在：

```text
metadata/truck_3d_box.json
```

其中 `axis_aligned_bbox.sim_area` 的格式是：

```text
[xmin, xmax, ymin, ymax, zmin, zmax]
```

当前值为：

```text
[-1.3668005466461182, 0.6289483308792114,
  0.09817560017108917, 0.7400363087654114,
  0.931169331073761, 1.820486068725586]
```

## 当前放置参数

truck 是用 `stack_on_top` 放置的：

```text
stack_axis = y
stack_side = negative
scale = 0.32
gap = 0.05
yaw_deg = 0.0
```

这里 `-y` 是这个 COLMAP/kitchen 场景中更接近“推土机上方”的方向。
