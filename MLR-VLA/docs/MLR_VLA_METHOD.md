# 面向双臂精密操作的多维光照鲁棒性后训练方法

MLR-VLA（Multi-dimensional Lighting-Robust Post-training for Vision-Language-Action Models）用于 X-Trainer 双臂插接。视频中左臂先抓起蓝色套筒，右臂随后抓起橙黄色插杆。两臂空中对准，插入后右爪松开，左爪继续持住组合件。照明变化可能同时影响套口边界、插杆颜色和夹爪轮廓。实验要验证已有任务策略能否保留正常光照表现，并在多种光照变化下减少插接失败。

![整体方法流程](../outputs/figures/method_pipeline.svg)

## 参考方法与项目差异

ChromaGuard 将 hue 置零，在保留颜色线索的条件下采样饱和度、HSV Value、对比度和锐度扰动。论文在真实操作上分析颜色线索丢失，并对增强参数做消融。本文借鉴固定色相的思想，以实际 V2 30K 权重为起点，采用 OpenPI JAX、相机协同增强和真实插接任务。默认范围、Gamma、色温、空间扰动及复合策略为本项目设计。论文的成功率属于原论文实验。 [ChromaGuard 第 3.3 节、第 5 节和附录 C、G](https://arxiv.org/html/2607.14698v2)

![官方与 MLR-VLA 预处理对比](../outputs/figures/training_comparison.svg)

## 多维建模

| 分支 | 初始概率 | 实现 |
|---|---:|---|
| 正常 | 30% | 保持拍摄光照，可按配置保留官方几何增强 |
| 强度与外观 | 30% | 固定色相，改变 S、V、对比度和锐度。V 缩放与 Gamma 二选一 |
| 色温 | 15% | 2700–9000 K，使用相对参考色温的线性 sRGB 通道增益 |
| 空间光照 | 15% | 在渐变、软边局部阴影、平滑高光、暗光与成像噪声中采样一个 |
| 复合 | 10% | 选择强度、色温、空间扰动中的两种，并降低叠加强度 |

根据 Kang 等人提出的黑体轨迹 xy 近似计算白点，转换成线性 sRGB 后保存为查找表。算子用 JAX 插值，根据目标与参考白点之比计算增益，并做亮度归一。标称 6500 K 可改成 V2 采集时的参考色温。默认使用部分色温增益以保留颜色辨识度。 [Planckian Jitter](https://github.com/TheZino/PlanckianJitter) · [Kang 等人方法和公开公式](https://colour.readthedocs.io/en/latest/generated/colour.temperature.CCT_to_xy_Kang2002.html)

模型输入的 RGB 值由 `[-1,1]` 转到 `[0,1]` 进行处理。非正常样本检查有限值、均值和临界像素比例。严重退化时先混合回原图，仍不达标则回退。均值和饱和比例无法确认销孔局部可辨识度，因此试训前需人工看实际模型分辨率下的示范帧。

![增强分支](../outputs/figures/lighting_dimensions.svg)

## 多相机协同

同一个样本共享类别、全局强度、目标色温、空间强度与复合类型。每路视角独立采样曝光响应、噪声键、阴影和高光中心及小角度偏移。相机键、缺失相机 mask、机器人状态、语言 token 和示教动作沿用 V2。二维扰动近似图像成像变化，跨相机阴影位置依赖各自的二维坐标。

![多相机机制](../outputs/figures/multiview_mechanism.svg)

![代码生成的增强样例](../outputs/augmentation_samples/camera_01_comparison.png)

![共享色温与独立阴影位置](../outputs/augmentation_samples/multiview.png)

## Flow Matching 后训练和验证

官方 π0.5 以噪声和动作的时间插值为模型输入，以噪声减动作作为流场目标。MLR-VLA 在视觉预处理阶段更换训练图像分布，复用原来的动作噪声、时间采样、Action Expert、SigLIP、Gemma 和去噪动作生成。全量加载 V2 30K 参数，初始化新的 AdamW 优化器，继承 V2 的 EMA 与动作接口。 [官方 OpenPI](https://github.com/Physical-Intelligence/openpi)

离线评估固定轨迹、光照设置和每帧推理噪声，同时计算真实动作误差和相对正常输入的动作偏差。候选模型先通过正常光照误差门槛，再按扰动平均 MAE 排序。后续真机试验在正常、低照度、高照度、侧光、暖光、冷光和复合场景下配对测试 V2 和候选模型，分别记录抓取失败、对准失败、插入失败和实际成功次数。当前样例来自合成 RGB，真实训练、光照鲁棒性指标和真机成功率待验证。

![服务器训练和验证流程](../outputs/figures/server_workflow.svg)
