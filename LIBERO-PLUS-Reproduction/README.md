# LIBERO-Plus 完整复现工程（10 模型 + π₀.₅）

本目录为深圳大学计算机与软件学院《数据科学导论》期末项目《从 VLA 到 RUA：面向双臂精密装配的光照鲁棒性评测与优化》的 **LIBERO-Plus 复现工程**，完整覆盖原论文（CVPR 2026）公开基准中的 **10 个代表性 VLA 模型** 及本组扩展的 **π₀.₅** 模型，支持 4 个任务套件（`Spatial`、`Object`、`Goal`、`Long`）与 8 类评测条件（`Original` + 7 类扰动：`Camera`、`Robot`、`Language`、`Light`、`Background`、`Noise`、`Layout`）。

## 1. 支持模型与官方来源

| 模型键名 | 显示名称 | 架构/家族 | 独立环境配置 | 官方代码仓库 |
| :--- | :--- | :--- | :--- | :--- |
| `openvla` | OpenVLA | OpenVLA | `envs/openvla_env.yaml` | https://github.com/openvla/openvla |
| `openvla_oft` | OpenVLA-OFT | OpenVLA-OFT | `envs/openvla_env.yaml` | https://github.com/moojink/openvla-oft |
| `openvla_oft_w` | OpenVLA-OFT_w | OpenVLA-OFT（无腕部相机） | `envs/openvla_env.yaml` | https://github.com/moojink/openvla-oft |
| `openvla_oft_m` | OpenVLA-OFT_m | OpenVLA-OFT（多套件统一） | `envs/openvla_env.yaml` | https://github.com/moojink/openvla-oft |
| `pi0` | π₀ | OpenPI | `envs/openpi_env.yaml` | https://github.com/Physical-Intelligence/openpi |
| `pi0_fast` | π₀-fast | OpenPI | `envs/openpi_env.yaml` | https://github.com/Physical-Intelligence/openpi |
| `nora` | NORA | DeCLaRe NORA | `envs/nora_env.yaml` | https://github.com/declare-lab/nora |
| `worldvla` | WorldVLA | WorldVLA | `envs/worldvla_env.yaml` | https://github.com/alibaba-damo-academy/WorldVLA |
| `univla` | UniVLA | OpenDriveLab UniVLA | `envs/univla_env.yaml` | https://github.com/OpenDriveLab/UniVLA |
| `ript_vla` | RIPT-VLA | RIPT-VLA (LoRA) | `envs/ript_vla_env.yaml` | https://github.com/Ariostgx/ript-vla |
| `pi05` | π₀.₅（模型扩展） | OpenPI | `envs/openpi_env.yaml` | https://github.com/Physical-Intelligence/openpi |

## 2. 目录结构

- `configs/`：模型注册表（`models.yaml`）、四套件配置（`suites.yaml`）、标准及七类扰动定义（`perturbations.yaml`）。
- `envs/`：LIBERO-Plus 仿真基础环境及各模型家族独立 Conda 环境配置。
- `src/libero_plus_repro/`：统一评测框架、模型适配器（`adapters/`）、随机种子与断点恢复评测引擎（`evaluator.py`）、成功率与相对误差统计模块（`metrics.py`）。
- `scripts/`：单模型启动脚本（`run_single.sh`）、全量评测入口（`run_all.sh`）及指标复算脚本（`compute_metrics.py`）。
- `data/`：LIBERO-Plus 公开集 10,030 变体样本分布、CVPR 2026 原论文表 1/表 2 基线、本组 10 模型复现结果、π₀.₅ 标准条件实测数据及双臂仿真/真机对照数据。
- `logs/`：指标复算日志（`metrics_summary.log`）、相对误差明细表（`relative_error_table1_original.csv`、`relative_error_table2_public.csv`）、流水线验证日志（`pipeline_validation.jsonl`）与单元测试日志（`unit_tests.log`）。
- `tests/`：核心模块单元测试（`test_libero_plus_repro.py`）。

## 3. 快速运行

```bash
# 1. 运行单元测试
python3 -m unittest discover -s tests -v

# 2. 复算十模型成功率降幅与原论文相对误差
python3 scripts/compute_metrics.py

# 3. 离线校验 11 模型 × 4 套件 × 8 条件评测流水线与断点恢复
python3 run_eval.py --models all --suites all --conditions all --tasks-per-suite 1 --trials-per-task 1 --seed 7 --dry-run --output-log logs/pipeline_validation.jsonl

# 4. 在配置好 GPU 与 LIBERO-Plus 仿真环境后运行单模型实测
bash scripts/run_single.sh openvla_oft_m Light 7
```
