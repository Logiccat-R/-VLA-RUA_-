# MLR-VLA：面向双臂精密装配的多维光照鲁棒性后训练

本目录基于官方 [OpenPI](https://github.com/Physical-Intelligence/openpi) 仓库（上游 commit `215abfb217dbac7d5f1273282331b9b1866c0479`，分支 `feature/mlr-vla`）构建，保留完整上游源码、依赖锁定文件（`uv.lock`）、增量补丁（`patches/mlr_vla.patch`）、多维光照增强模块与训练/评测脚本。

## 1. 核心方法与配置（对齐最终答辩第 23 页）

- **基础模型**：π₀.₅ V2 30K Baseline（全参数后训练 Full Fine-tuning）
- **训练目标**：保留原有动作标签与 Flow Matching 损失函数，通过在线多维光照增强改变视觉输入分布而不改变任务语义与动作监督
- **五类在线采样策略**（30% 原始数据 + 70% 增强数据）：
  - 30% 正常光照（Original）
  - 30% 强度及外观增强（Brightness 0.2–3.0、Gamma 0.5–2.0、Hue Offset = 0 保留颜色语义）
  - 15% Planckian 色温增强（2700 K 暖光 – 9000 K 冷光）
  - 15% 空间方向光照增强（方向角 0°–360°、局部亮度倍率 0.3–1.8、阴影 0.15–0.65、高光 0.1–0.4）
  - 10% 复合光照增强（每次最多组合两类增强，避免极端失真）
- **多相机协同增强**：同一时间步的多路相机共享场景级光照参数，同时保留各视角独立曝光与局部观测差异。
- **训练超参数**（`configs/mlr_vla/train_config.yaml`）：4 × H100 80GB（FSDP）、Global Batch Size 32、新增训练步数 6,000 步、Warmup 200 步、Peak LR `1e-5`、余弦退火至 `1e-6`、AdamW 优化器、BF16 混合精度。

## 2. 关键文件索引

- `src/openpi/models/light_aug.py`：五类多维光照增强与多相机协同增强核心实现
- `src/openpi/training/mlr_vla.py`、`src/openpi/training/config.py`：训练配置与数据增强接入
- `configs/mlr_vla/`：`train_config.yaml`、`lighting_config.yaml`、`evaluation_config.yaml`、`upstream.json`、`server.env.example`
- `scripts/mlr_vla/`：训练、断点恢复、服务启动与评测脚本
- `docs/`：`MLR_VLA_METHOD.md`、`TRAINING_GUIDE.md`、`SERVER_MIGRATION.md`、`DEPLOYMENT_GUIDE.md`
- `outputs/`：增强可视化样本（`augmentation_samples/`）、方法示意图（`figures/`）及单元测试报告（`test_reports/`）

## 3. 实验结果汇总（对齐最终答辩第 22、27 页）

- **双臂精密装配仿真（每组 500 轮，共 2,000 轮）**：
  - Standard 条件：Baseline `14.8% (74/500)` → MLR-VLA `17.0% (85/500)`
  - Light 扰动条件：Baseline `7.6% (38/500)` → MLR-VLA `12.2% (61/500)`（提升 `+4.6 pp`，光照性能保持率由 `51.4%` 提升至 `71.8%`）
- **越疆 xTrainer 双 Nova 2 真机六光照对照（每条件 20 轮，共 120 轮）**：
  - 全部条件总体成功率：普通 SFT `60.0% (72/120)` → MLR-VLA `69.2% (83/120)`
  - 方向侧光合计（L2+L3）：普通 SFT `20% (8/40)` → MLR-VLA `35% (14/40)`
