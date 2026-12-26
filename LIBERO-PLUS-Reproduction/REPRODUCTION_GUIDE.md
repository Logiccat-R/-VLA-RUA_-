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

运行 `python3 scripts/compute_metrics.py` 自动输出：
- `logs/relative_error_table1_original.csv`：Original 标准条件下 10 模型与原论文表 1 的相对误差对照（10/10 格满足 ≤5% 相对误差要求）。
- `logs/relative_error_table2_public.csv`：七类扰动公开集下 10 模型与原论文表 2 的逐格相对误差明细。
- `logs/relative_error_summary.json` 与 `logs/metrics_summary.log`：达标格数统计及十模型等权平均降幅汇总。
