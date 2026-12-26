# 全项目复现与运行指南

## 1. 环境要求
- 基础验证与统计复算：Python 3.10+、`numpy`、`pyyaml`
- LIBERO-Plus 仿真评测：Linux + NVIDIA GPU + MuJoCo + Conda（详见 `LIBERO-PLUS-Reproduction/envs/`）
- MLR-VLA 后训练：4 × H100 80GB + `uv` + Python 3.11 + JAX 0.5.3（详见 `MLR-VLA/docs/TRAINING_GUIDE.md`）
- Light-RUA 监督框架：Python 3.10+ 标准库

## 2. 分模块复现步骤

### 2.1 LIBERO-Plus 10 模型 + π₀.₅ 基准复现
```bash
cd LIBERO-PLUS-Reproduction
python3 -m unittest discover -s tests -v
python3 scripts/compute_metrics.py
# GPU 环境下运行单模型实测（默认随机种子 7，自动支持断点恢复）
bash scripts/run_single.sh openvla_oft_m Light 7
```

### 2.2 MLR-VLA 多维光照后训练
```bash
cd MLR-VLA
# 参考 configs/mlr_vla/server.env.example 配置路径后启动 6,000 步后训练
bash scripts/mlr_vla/train_mlr_vla.sh
```

### 2.3 Light-RUA 混合推理监督
```bash
cd Light-RUA
python3 -m unittest -v
python3 light_rua.py --backend demo --seed 42 --output outputs/decision_trace.json
```

## 3. 一键整体验证
在项目根目录运行：
```bash
python3 run_checks.py
```
