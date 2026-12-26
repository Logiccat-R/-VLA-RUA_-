# Light-RUA：Astra 主动监督与 π₀.₅ 混合推理框架

本目录实现答辩第 25–26 页提出的 **Light-RUA**（Lighting-Aware Robot-Use Agent）混合式推理优化框架，采用 **Astra 主动感知/异常判断 + π₀.₅ 连续动作执行** 的协同架构：

- **抓取阶段（`grasp`）**：由 π₀.₅ VLA 策略连续执行基础抓取动作；
- **对准与插入阶段（`align` / `insert`）**：由 Astra 视觉监督模块复核插销与孔沿的可见性、对准状态与置信度，按状态机输出 `continue_vla`（继续执行）、`reobserve`（更换视角或重新观察）、`realign_vla`（触发 VLA 重新对准纠错）或 `pause`（超限/置信度异常时安全暂停）。

## 1. 环境与运行方式

仅依赖 Python 3.10+ 标准库，无需额外第三方依赖。

```bash
# 运行单元测试
python3 -m unittest -v

# 运行离线状态机轨迹验证并生成决策日志
python3 light_rua.py --backend demo --seed 42 --output outputs/decision_trace.json
```

## 2. Astra 视觉监督 API 接入

在线部署时，通过环境变量配置视觉监督接口：

```bash
export RUA_ENDPOINT="https://<vision-gateway>/v1/assess"
export RUA_MODEL="astra-vision"
export RUA_API_KEY="<your-api-key>"
python3 light_rua.py --backend api --events observations.json --config config.json
```

接口返回标准 JSON `{"aligned": true, "visible": true, "confidence": 0.95, "explanation": "..."}`；任意网络超时、字段异常或置信度越界均自动触发 `pause` 安全保护机制。

## 3. 真机六光照对照结果（对齐最终答辩第 26–27 页）

- 全部条件总体成功率：`72.5% (87/120)`（普通 SFT `60.0%`，MLR-VLA `69.2%`）
- 方向侧光合计（L2+L3）：`45% (18/40)`（普通 SFT `20%`，MLR-VLA `35%`）
- 异常触发后纠错恢复率：L1 `50% (1/2)`、L2 `40% (2/5)`、L3 `40% (2/5)`、L4 `50% (1/2)`、L5 `33.3% (1/3)`
