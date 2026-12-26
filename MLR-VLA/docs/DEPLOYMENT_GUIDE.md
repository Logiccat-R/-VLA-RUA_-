# 离线评估与部署

## 验证轨迹格式

使用独立验证轨迹。将授权采集的 V2 客户端输入导出成每条轨迹一个 NPZ，字段名、形状和坐标系沿用原部署契约。保留部署提示词、相机格式、机器人状态，以及对应时刻的示教动作 chunk。对同一真实轨迹记录时，可通过前移示教动作生成未来 chunk，尾段不足用 `action_valid` 标记。

```json
{
  "split": "held_out",
  "ground_truth_units": "v2_policy_output",
  "camera_keys": ["<actual_v2_camera_key_1>", "<actual_v2_camera_key_2>"],
  "trajectories": ["episode_001.npz", "episode_002.npz"]
}
```

每个 NPZ 内相机数据为 `[T,H,W,3]` 或 `[T,3,H,W]` uint8 RGB，扰动保持原轴顺序。其他 V2 输入同样以 T 为首维，语言使用 Unicode 数组。额外字段 `gt_actions` 为 `[T,Horizon,真实输出动作维度]`，必须与原策略反归一化后的输出维度、物理单位和坐标一致。`action_valid` 为可选 `[T,Horizon]` 布尔数组。模型内部 padding 后的维度由 V2 模型配置决定，评估噪声会按模型内部形状构造。清单内路径相对于清单文件。重叠的诊断数据显式标为 `training_overlap`，运行时加入 `--allow-training-overlap`。

```bash
bash scripts/mlr_vla/evaluate.sh --env /path/server.env --manifest /path/holdout.json
bash scripts/mlr_vla/evaluate.sh --env /path/server.env --dry-run \
  --manifest /path/holdout.json --checkpoint /path/to/mlr/checkpoint
```

离线条件固定在 `evaluation_config.yaml`。同一帧在不同 checkpoint 及光照条件下使用相同的采样噪声。MAE 与 RMSE 对真实示教动作计算，偏差另外与相同模型的正常光照输出比较。计时包含策略预处理、模型调用及同步，首次编译在统计前完成。报告的动作误差是离线筛选指标，真机成功率需采集真实执行结果。

## WebSocket 推理

```bash
bash scripts/mlr_vla/serve.sh --env /path/server.env --checkpoint /path/to/mlr/checkpoint
```

部署默认读取候选 checkpoint 保存的 V2 归一化资产，保持 V2 policy transforms 以及状态、prompt 和动作约定。服务监听默认 `127.0.0.1:8000`，可由已授权的操作者在安全网络内配置 `POLICY_HOST` 与 `POLICY_PORT`。推理阶段的模型配置关闭光照增强，且官方采样路径调用 `train=False`。用上述离线命令检查动作形状、有限值、范围和延迟，然后再按 V2 原来的部署流程测试 WebSocket。

真机试验前由现场人员检查双臂工作区和安全装置，核对相机顺序、动作坐标、夹爪语义和急停。评估时按视频动作单独记录抓取、对准、插入和释放后的保持结果。脚本中的 dry-run 仅处理录制输入。
