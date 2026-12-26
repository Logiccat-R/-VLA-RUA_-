# MLR-VLA 工程交付说明

## 1. 上游版本与依赖锁定
- 上游仓库：`https://github.com/Physical-Intelligence/openpi`
- 上游 Commit：`215abfb217dbac7d5f1273282331b9b1866c0479`（Tree：`61c9f9e5f379d2ce053fa84a93d7f04eef8ee4b8`）
- 子模块锁定：ALOHA `d1dc83afd89ded4379851257fe5d85632d31d5ec`、LIBERO `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`
- 核心依赖（`uv.lock`，Python 3.11）：JAX 0.5.3、Flax 0.10.2、Orbax 0.11.13、Optax 0.2.4、Augmax 0.3.4

## 2. 工程验证与测试报告
- CPU 单元测试（17 项，涵盖五类光照分布采样频率、质量保护、多相机协同一致性）：全部通过（见 `outputs/test_reports/windows_py311_jax053_unittest.txt`、`outputs/test_reports/windows_cpu_unittest.txt`）
- 20,000 场景蒙特卡洛采样经验分布：`29.625%` / `29.890%` / `14.625%` / `15.795%` / `10.065%`，与设定概率 `[0.30, 0.30, 0.15, 0.15, 0.10]` 一致
- Flax NNX 静态配置、上游推理与锁文件不变量检查、Shell 脚本语法检查：全部通过（见 `outputs/test_reports/`）
- 增强样本可视化与方法图：已导出 35 份图像/元数据样本（`outputs/augmentation_samples/`）与 5 幅矢量图（`outputs/figures/`）
