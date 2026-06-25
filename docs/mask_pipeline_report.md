# Mask 生成与使用流程整理

本文整理当前 truck 场景中 mask 相关的完整流程：mask 怎么生成、为什么要用 SAM2 而不是只用 GrabCut、这些 mask 后续如何进入 3D Gaussian 提取，以及目前已有的可视化结果。

## 1. 总体流程

当前流程不是直接把 GrabCut 的结果当成最终 mask，而是把 GrabCut 当成一个快速的“目标粗定位器”，再用 SAM2 重新分割目标边界。

```text
训练图像
  -> GrabCut 矩形初始化，得到粗 foreground mask
  -> 从粗 mask 提取目标 bounding box
  -> 用 box prompt 调 SAM2
  -> SAM2 输出多候选 mask
  -> 根据粗 mask 一致性、面积合理性、SAM2 score 选一个候选
  -> 保存 SAM2 二值 mask、overlay 预览、统计信息
  -> 下游用于中心投影投票 / GaussianCut
```

相关输入输出：

```text
原始训练图像:
data/tandt_db/tandt/truck/images

GrabCut 粗 mask:
data/tandt_db/tandt/truck/masks_grabcut512

SAM2 最终 mask:
data/tandt_db/tandt/truck/masks_sam2_l_box

SAM2 overlay 预览:
data/tandt_db/tandt/truck/masks_sam2_l_box_preview

SAM2 统计:
data/tandt_db/tandt/truck/masks_sam2_l_box_stats.json
```

## 2. 第一步：GrabCut 粗 mask

GrabCut 的作用是快速给每张训练图一个大致的前景区域。我们给它一个归一化矩形，矩形大概包住卡车，GrabCut 根据颜色和局部对比把框内像素分成前景/背景。

当前命令：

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

这一步的优点是快，不需要深度模型，也不需要人工逐张标注。缺点也很明显：它主要依赖颜色和矩形初始化，不理解“卡车”这个物体，所以容易把路面、栏杆、桌椅、阴影等和卡车颜色相近或空间接近的背景一起圈进来。对于后面的 3D Gaussian 筛选来说，这种错误会被多视角投票或 graph cut 继续传播。

## 3. 第二步：SAM2 高质量 mask

SAM2 这一步使用 GrabCut 的粗 mask 作为 prompt 来源。脚本会先把 GrabCut mask 清理一下，然后从白色区域算出一个 bounding box。完整跑的版本没有额外点 prompt，只使用 box prompt：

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

脚本内部做的事情：

```text
1. 读取原图和对应 GrabCut 粗 mask。
2. 将粗 mask 二值化，白色为前景，黑色为背景。
3. 对粗 mask 做 close/open，填小洞并去掉零散噪声。
4. 从粗 mask 前景区域计算 box prompt，并加少量 padding。
5. 调 SAM2，对同一张图输出多个候选 mask。
6. 选择与粗 mask 大体一致、面积合理、SAM2 score 较高的候选。
7. 保存最终二值 mask。
8. 额外保存 overlay 图，方便人工检查边界。
```

当前完整结果：

```text
used images: 251 / 251
mean IoU with GrabCut prompt: 0.6907
mean area ratio to GrabCut prompt: 0.9660
mean SAM2 score: 0.8182
```

这里的 IoU 不是和人工标注的真实精度，只表示 SAM2 输出和 GrabCut 粗 prompt 的相似程度。IoU 没有接近 1 并不是坏事，因为我们本来就希望 SAM2 能修正 GrabCut 的粗边界和背景误分。

## 4. 为什么用 SAM2，而不是 GrabCut-only

只用 GrabCut 可以把 pipeline 跑通，但不适合作为最终 mask 来源，原因有三点。

第一，GrabCut 是低层图像分割。它主要看颜色、纹理和矩形初始化，不知道目标是卡车。truck 场景里，车底阴影、路面、栏杆、桌椅和车身周围区域经常会被粗略包含进前景。

第二，mask 错误会影响 3D Gaussian 的判断。中心投影基线会把 Gaussian 投影到多张图里，看它落在前景还是背景。如果 2D mask 把背景当成前景，这些背景 Gaussian 就会拿到前景票。GaussianCut 也类似，它用 mask 给 Gaussian 提供 source/sink 证据，粗 mask 的错误会影响 graph cut 的初始证据。

第三，SAM2 的边界更贴合物体。SAM2 接收 box prompt 后，会基于图像内容重新预测目标区域，而不是简单继承 GrabCut 的白色区域。它通常能去掉 GrabCut 多包进去的路面和散乱背景，同时保留车身轮廓、车头、车厢等主要结构。

当前 truck 的实测也支持这个判断：

```text
中心投影基线，threshold=0.50:
GrabCut mask 保留 365,615 / 1,047,082 Gaussians
SAM2 mask    保留 296,310 / 1,047,082 Gaussians

中心投影基线，threshold=0.70:
GrabCut mask 保留 200,359 / 1,047,082 Gaussians
SAM2 mask    保留 215,100 / 1,047,082 Gaussians

GaussianCut 20 views:
GrabCut mask graph cut foreground: 150,812 / 1,047,082 Gaussians
SAM2 mask    graph cut foreground: 177,924 / 1,047,082 Gaussians
```

定性上，SAM2 版本的背景残留更少，同时比 GrabCut 高阈值版本更不容易把轮胎、底盘等暗色结构切掉。它不是完美的，部分视角的车厢尾部和暗部仍会有噪点或保守切割，但整体比 GrabCut-only 更适合作为下游 3D Gaussian 提取的输入。

## 5. 2D mask 可视化

下面这张图按列展示了：原图、GrabCut 粗 mask、SAM2 mask、SAM2 overlay、SAM2 抠出的 object-only 图片。可以看到 GrabCut 更像“粗框出来”，SAM2 边界更贴近卡车，但在遮挡、暗部和车厢尾部仍有少量误差。

![mask pipeline comparison](assets/mask_pipeline/mask_pipeline_comparison_grid.jpg)

单独示例：

| 视角 | 原图 | SAM2 mask | SAM2 分割图片 |
| --- | --- | --- | --- |
| 000001 | ![](assets/mask_pipeline/000001_original.jpg) | ![](assets/mask_pipeline/000001_sam2_mask.png) | ![](assets/mask_pipeline/000001_sam2_cutout.png) |
| 000140 | ![](assets/mask_pipeline/000140_original.jpg) | ![](assets/mask_pipeline/000140_sam2_mask.png) | ![](assets/mask_pipeline/000140_sam2_cutout.png) |

## 6. mask 如何进入后续 3D Gaussian 提取

### 6.1 中心投影投票基线

中心投影基线使用的是 SAM2 生成的多视角 2D mask：

```text
data/tandt_db/tandt/truck/masks_sam2_l_box
```

它对每个 Gaussian center 做多视角投影：

```text
1. 把 Gaussian center 投影到每张训练图。
2. 如果投影点落在图像范围内，就查对应位置的 mask。
3. 落在 SAM2 前景里，前景票 +1。
4. 落在 SAM2 背景里，背景票 +1。
5. 得到 foreground score = 前景票 / 有效投影视角数。
6. 根据阈值保留前景 Gaussian。
```

当前 SAM2 基线输出：

```text
threshold=0.50:
models/truck_object_sam2_t05/point_cloud/iteration_3000/point_cloud.ply

threshold=0.70:
models/truck_object_sam2_t07/point_cloud/iteration_3000/point_cloud.ply
```

### 6.2 GaussianCut

GaussianCut 也使用 2D mask 作为输入证据，但它不是简单按中心点投票，而是先用 mask 给 Gaussians 累积前景/背景证据，再把 Gaussians 建成图，用 graph cut 做前景/背景切分。

为了做 20-view 测试，SAM2 mask 被整理到了 GaussianCut 需要的目录：

```text
data/tandt_db/tandt/truck_gaussiancut_sam2_gc20/multiview_masks
```

注意这个目录只是把 SAM2 mask 选前 20 个视角并整理成 GaussianCut 输入格式，不是重新生成了一套 mask。

GaussianCut 的最终前景 PLY 在：

```text
models/truck_3dgs_quick/graphcut_truck_gc20_sam2/gaussians_source.ply
```

几个容易混淆的目录：

```text
graphcut_truck_gc20_sam2:
  graph cut 的核心输出目录。
  gaussians_source_multiview.ply 是 coarse 阶段的前景高斯。
  gaussians_source.ply 是 graph cut 后的最终前景高斯。

coarse_truck_gc20_sam2:
  用 coarse source Gaussians 渲染出的诊断图。
  用来检查初始 mask/splatting 证据。

fine_gc_truck_gc20_sam2:
  用 graph cut 后的最终 source Gaussians 渲染出的诊断图。
  select/renders/*.png 是最终前景 Gaussian 的渲染图。
  select/masks/*.png 是最终前景 Gaussian 渲染出来的 silhouette。
```

`fine_gc_truck_gc20_sam2/select/masks` 里的 mask 不是 SAM2 的输入 mask，而是“最终分割出的 3D Gaussians 再渲染回图像”得到的 mask，用于检查 graph cut 的输出效果。

## 7. 下游分割出的 3DGS 渲染结果

下面展示的是用 SAM2 mask 做下游高斯提取后的渲染诊断图。上排是原始 3DGS 和中心投影投票结果；下排是 GaussianCut 的 coarse/fine 结果和 fine 阶段渲染出的 silhouette。

![downstream 3dgs results](assets/mask_pipeline/downstream_3dgs_results_grid.jpg)

从这组图可以看到：

```text
SAM2 + 中心投影投票:
  能把主体卡车保留下来，但仍有雾状/漂浮背景残留。
  threshold=0.70 比 threshold=0.50 背景更少，但也更容易损伤边界。

SAM2 + GaussianCut:
  对背景去除更激进，物体更集中。
  fine_gc 是 graph cut 后的最终诊断渲染。
  最终 PLY 不在 fine_gc 目录，而在 graphcut_truck_gc20_sam2/gaussians_source.ply。
```

### 7.1 truck 251-view GaussianCut 补充实验

之前的 truck GaussianCut 只用了 20 张 SAM2 mask，视角覆盖不足。由于 truck 有 251 张训练图和 251 张 SAM2 mask，这里重新整理了全视角 GaussianCut 输入：

```text
data/tandt_db/tandt/truck_gaussiancut_sam2_gc251_t07/multiview_masks
```

本次实际处理了 251 张 mask，使用 `foreground_threshold=0.7`。输出数量如下：

| 方法 | 保留 Gaussians |
| --- | ---: |
| 原始 truck 3DGS | 1,047,082 |
| 中心投影投票 SAM2 t07 | 215,100 |
| GaussianCut SAM2 20-view final | 177,924 |
| GaussianCut SAM2 251-view t07 final | 198,579 |

新的最终前景 PLY：

```text
models/truck_3dgs_quick/graphcut_truck_gc251_sam2_t07/gaussians_source.ply
```

为了方便直接渲染，也包装成了标准 3DGS model 目录：

```text
models/truck_object_gc251_sam2_t07/point_cloud/iteration_3000/point_cloud.ply
models/truck_object_gc251_sam2_t07/train/ours_3000/renders
```

完整训练视角已经渲染出 251 张。对比图如下：

![truck gc251 sam2 comparison](assets/mask_pipeline/truck_gc251_sam2_comparison_grid.jpg)

从结果看，251-view 版本比 20-view 更符合“多视角约束”的预期：它不再只依赖少数局部视角，最终前景数量从 177,924 增加到 198,579，说明一些 20-view 没覆盖充分的车身高斯被重新保留下来；同时相比中心投影投票，GaussianCut 仍然更强地压掉了地面和周围背景。

## 8. lego / materials 的 100-view GaussianCut 补充实验

前面的 truck GaussianCut 试验只用了 20 张输入 mask。这个数量对环绕物体的 3DGS 来说偏少，因为 20 个视角不能覆盖大部分观察方向，所以 graph cut 只能在被这些视角强约束到的区域更可靠地判断前景/背景，没被充分看到的背景高斯容易残留。

因此在 lego 和 materials 上重新试了一组 100-view GaussianCut。这里没有重新跑 SAM2，因为 Blender synthetic 数据本身带 alpha 通道，可以直接把 alpha 当作高质量物体 mask。输入整理到：

```text
data/lego_gaussiancut_alpha100/multiview_masks
data/materials_gaussiancut_alpha100/multiview_masks
```

这次 GaussianCut 的 `multiview` 阶段实际处理的是 100 张 mask，而不是 20 张。每个场景又分别试了两个前景阈值：

```text
threshold=0.50: 保守一些，尽量少误删物体
threshold=0.70: 更激进，倾向于删更多背景
```

数量对比如下：

| 场景 | 方法 | 保留 Gaussians | 完整渲染数 |
| --- | ---: | ---: | ---: |
| lego | original | 131,916 | 300 |
| lego | 中心投影投票 alpha t07 | 100,910 | 300 |
| lego | GaussianCut 100-view alpha t05 | 74,335 | 300 |
| lego | GaussianCut 100-view alpha t07 | 72,650 | 300 |
| materials | original | 66,619 | 300 |
| materials | 中心投影投票 alpha t07 | 33,362 | 300 |
| materials | GaussianCut 100-view alpha t05 | 21,167 | 300 |
| materials | GaussianCut 100-view alpha t07 | 21,133 | 300 |

标准渲染对比图：

![lego materials gaussiancut 100-view comparison](assets/gaussiancut_alpha100/standard_original_vote_gc100_t05_t07_grid.jpg)

对应最终 PLY：

```text
models/lego_object_gc100_alpha_t05/point_cloud/iteration_3000/point_cloud.ply
models/lego_object_gc100_alpha_t07/point_cloud/iteration_3000/point_cloud.ply
models/materials_object_gc100_alpha_t05/point_cloud/iteration_3000/point_cloud.ply
models/materials_object_gc100_alpha_t07/point_cloud/iteration_3000/point_cloud.ply
```

从结果看，100-view GaussianCut 比中心投影投票更激进。lego 里，GaussianCut 明显压掉了更多地面、阴影和游离背景，但底座边缘也会有一定过切；`t05` 和 `t07` 的最终数量很接近，`t05` 稍微更稳。materials 是多物体场景，GaussianCut 会更倾向保留强连接、强一致的部分，小物体和边缘区域更容易被削掉；如果目标是“尽量提纯”，GaussianCut 有价值，如果目标是“尽量保完整”，中心投影投票的 `t07` 更安全。

## 9. 当前结论

当前 mask 流程最合理的表述是：

```text
我们先用 GrabCut 在每个训练视角中快速定位目标物体的粗区域，
再将粗 mask 转换为 SAM2 的 box prompt，由 SAM2 生成更贴合物体边界的高质量 2D mask。
这些多视角 SAM2 mask 随后作为 3D Gaussian 前景/背景判断的输入，
分别用于中心投影投票基线和 GaussianCut graph cut 方法。
```

课程报告里建议把 GrabCut 定位为“自动 prompt bootstrap”，而不是最终方法。最终方法应写成“SAM2 mask guided 3D Gaussian extraction”，因为真正提升下游分割质量的是 SAM2 产生的边界更干净、背景误分更少的多视角 mask。
