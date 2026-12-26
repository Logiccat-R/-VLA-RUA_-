# 智算平台训练指南

## 准备工程与输入

1. 上传完整源码包，或按照 [迁移指南](SERVER_MIGRATION.md) 在已有 V2 工程中检查并应用 patch。官方快照本身不包含 X-Trainer V2 的任务专用配置。
2. 在 Linux 智算实例上使用已能运行 V2 的 OpenPI JAX 环境。已有环境不在 `.venv` 时，在当前 shell 导出 `MLR_PYTHON=/绝对路径/bin/python`。确认该 Python 能读到当前项目的 `src` 和 V2 的依赖。
3. 确认 `OUTPUT_DIR` 是有空间的可写持久化挂载盘。检查训练资源和平台到期时间。默认预检要求 200 GiB 可用，按所需 checkpoint 大小、数据空间与保留计划调整配置。

```bash
cp configs/mlr_vla/server.env.example configs/mlr_vla/server.env
```

| 设置 | 填什么 |
|---|---|
| `V2_CONFIG_NAME` | 已在原工程注册的 V2 TrainConfig 名 |
| `V2_CHECKPOINT_DIR` | V2 步目录 `…/30000`，里面有 OpenPI JAX `params/` |
| `DATASET_DIR` | 原始 V2 LeRobot 数据的准确根目录，含 `meta/info.json`、`data/` 和所需视频 |
| `ASSETS_DIR` | 包含 `<V2 asset_id>/norm_stats.json` 的上一级目录，通常可用 V2 checkpoint 的 `assets/` |
| `OUTPUT_DIR` | 已存在的可写持久化目录 |
| `RUN_NAME` | 可区分实验的目录名 |
| `VALIDATION_MANIFEST` | 固定验证轨迹清单，格式见 [部署指南](DEPLOYMENT_GUIDE.md) |

原始 TrainConfig 决定模型版本、任务数据变换和归一化资产 ID。预检验证数据目录、规范化字段及 GPU 后端。实际权重结构和形状由试训加载时验证。用训练日志和文件来源核对权重确为 V2 30K。目录名 `30000` 只能核对步目录约定。

## 实际数据检查、短测和正式训练

```bash
bash scripts/mlr_vla/preflight.sh
python scripts/mlr_vla/visualize_augmentations.py \
  --input /path/to/authorized_base_rgb.png \
  --input /path/to/authorized_left_rgb.png \
  --input /path/to/authorized_right_rgb.png \
  --output /persistent/path/augmentation_review --seed 42

bash scripts/mlr_vla/smoke_test.sh
bash scripts/mlr_vla/train.sh
```

用既有环境 Python 启动可视化前，设置 `PYTHONPATH="$PWD/src:$PWD/packages/openpi-client/src"`。检查不同视角下蓝色套筒开口、橙黄色插杆和夹爪边缘仍可辨识。短测默认 75 次更新，保存到独立的 `<RUN_NAME>.smoke` 目录。观察真实数据 batch、有限的 loss/梯度指标、GPU 占用和同目录下的 checkpoint 项。正式训练重新从 V2 30K 权重开始，使用 BF16、4 卡 FSDP、全局 batch 32，默认 6,000 次更新。配置规定每 500 更新保存并保留 1,000 的倍数及最后一个 checkpoint。

真实数据增强检查通过后，可以在平台允许的后台任务方式或现有 `tmux` 中启动完整流程。训练脚本会持久化日志，命令可在终端断开后由后台进程继续运行。

```bash
nohup bash scripts/mlr_vla/run_pipeline.sh --env /absolute/path/server.env \
  > /persistent/path/pipeline.log 2>&1 < /dev/null &
```

在已有试训结果的同名目录，直接使用 `train.sh` 启动正式训练。整条 pipeline 会重新调用短测，且同名阶段目录会防止覆盖。训练与短测的日志位于 `OUTPUT_DIR/logs/`。候选 checkpoint 位于 `OUTPUT_DIR/checkpoints/pi05_v2_30k_mlr_vla/RUN_NAME/`。平台接近到期时以已写完的 Orbax checkpoint 为准，预留离线验证和导出时间。

## 恢复、评估和部署

```bash
bash scripts/mlr_vla/resume.sh --env /absolute/path/server.env
bash scripts/mlr_vla/evaluate.sh --env /absolute/path/server.env
bash scripts/mlr_vla/serve.sh --env /absolute/path/server.env
```

恢复会校验上次保存的路径、模型配置、训练超参数、照明配置和两份数据资产摘要，使用最新已完成的 OpenPI checkpoint 及其优化器状态。复用内部训练步数作为 PRNG 步索引，数据 loader 会重新构造，恢复后样本序列可能不同。没有完成的 checkpoint 时，使用不同 RUN_NAME 从 V2 重新开始。正常运行期间可用另一个终端查看持久化日志和 NVIDIA 资源。

`evaluation/<RUN_NAME>/robustness.json` 记录 V2 和候选 checkpoint 的动作误差与延迟。`best_checkpoint.json` 给出通过正常光照门槛的候选及部署命令。若更改总训练步数或照明配方，请使用新实验，重设学习率前先确定是否需要新调度器及优化器。 [真机部署兼容与 dry-run](DEPLOYMENT_GUIDE.md)
