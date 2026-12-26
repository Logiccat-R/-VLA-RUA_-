# 从 VLA 到 RUA：面向双臂精密装配的光照鲁棒性评测与优化

**课程**：深圳大学 计算机与软件学院《数据科学导论》（2026 秋，任课教师：章秦）  
**小组成员**：黄雪柔（2024352034）、刘安琪（2024044039）、刘嘉甜（2024080186）  
**复现论文**：*LIBERO-Plus: A Progressive Robustness Benchmark for Visual-Language-Action Models* (CVPR 2026)

## 项目目录总览

| 目录 / 文件 | 功能说明 |
| :--- | :--- |
| `LIBERO-PLUS-Reproduction/` | LIBERO-Plus 10 模型 + π₀.₅ 完整评测代码、独立环境配置、断点恢复引擎、实验汇总数据与误差复算日志 |
| `MLR-VLA/` | 基于 OpenPI（π₀.₅ V2 30K）的多维光照鲁棒性后训练完整源码、配置、补丁与测试报告 |
| `Light-RUA/` | Astra 主动监督与 π₀.₅ 混合推理状态机、API 适配接口、决策轨迹与单元测试 |
| `REPRODUCTION_GUIDE.md` | 三大模块完整环境搭建、复现执行与指标核验指南 |
| `run_checks.py` | 一键全量工程自检脚本（语法检查、单元测试、指标复算、流水线校验） |
| `logs/run_checks.log` | 一键全量自检运行日志 |

## 快速一键验收

```bash
python3 run_checks.py
```

该脚本将依次执行全项目 Python 语法检查、`LIBERO-PLUS-Reproduction` 与 `Light-RUA` 单元测试、十模型相对误差统计复算，以及 11 模型 × 4 套件 × 8 条件评测流水线校验，并将完整输出写入 `logs/run_checks.log`。
