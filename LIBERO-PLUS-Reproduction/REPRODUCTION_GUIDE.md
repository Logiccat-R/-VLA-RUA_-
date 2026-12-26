# LIBERO-Plus 复现指南

## 1. 环境准备

1. 创建 LIBERO-Plus 基础仿真环境：
   ```bash
   conda env create -f envs/libero_plus_base.yaml
   conda activate libero-plus-base
   ```
2. 按需创建目标模型家族对应的推理环境（如 `envs/openvla_env.yaml`、`envs/openpi_env.yaml`、`envs/nora_env.yaml`、`envs/worldvla_env.yaml`、`envs/univla_env.yaml`、`envs/ript_vla_env.yaml`）。
3. 对于 OpenPI 系列模型（`pi0`、`pi0_fast`、`pi05`），先在 OpenPI 环境中启动策略推理服务：
   ```bash
   uv run scripts/serve_policy.py --env LIBERO --default-prompt ""
   ```
   然后通过 `OPENPI_POLICY_HOST` 与 `OPENPI_POLICY_PORT` 指定服务地址。

## 2. 评测配置与断点恢复

- **随机种子**：默认固定 `--seed 7`，每个回合按 `seed + task_index * 1000 + trial_index` 派生独立种子，保证跨机器可复现。
- **逐回合日志**：评测结果以 JSONL 格式实时追加写入 `--output-log` 指定路径。
- **断点恢复**：默认开启断点恢复模式（可通过 `--no-resume` 关闭）。当任务中断后重新执行相同命令时，程序会自动读取已有 JSONL 日志中的 `episode_id` 并跳过已完成回合。

## 3. 指标统计与误差核对

运行 `python3 scripts/compute_metrics.py`，从本组汇总成功率和论文对照 CSV 复算 arXiv v3 表 1 与 CVPR 2026 正式版表 2 的误差。逐项结果写入 `logs/relative_error_table1_arxiv_v3.csv`、`logs/relative_error_table2_public.csv`，统计写入 `logs/relative_error_summary.json`。

`logs/pipeline_validation.jsonl` 的 352 条记录来自 `run_eval.py --dry-run`。其全零图像输入和预设的 `success: true` 用于链路自检，未参与实测成功率或误差统计。
