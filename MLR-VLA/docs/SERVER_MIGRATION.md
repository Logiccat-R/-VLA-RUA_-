# 迁移到现有 V2 OpenPI

## 源码版本

官方源码提交为 `215abfb217dbac7d5f1273282331b9b1866c0479`。当前工程从该提交的官方 GitHub 源码归档导入本地 `feature/mlr-vla` 分支，因 Git HTTPS 网络连接失败采用归档恢复方式。记录了 ALOHA、LIBERO 子模块精确版本和独立归档地址，见 `configs/mlr_vla/upstream.json`。两者属于官方示例，MLR-VLA 的训练依赖 V2 自身 LeRobot 工程。在有 GitHub 访问的机器上，可在真正的官方克隆中使用 `git submodule update --init --recursive` 恢复，也可从清单对应快照恢复到第三方目录。

## 应用迁移包

在服务器已有 V2 Git 工作区的干净实验分支操作。把迁移包解到仓库外，保留 V2 自定义相机、动作、数据转换和策略客户端。

```bash
git status --short
git switch -c feature/mlr-vla
bash /path/to/migration/scripts/mlr_vla/check_compatibility.sh /path/to/migration/patches/mlr_vla.patch
git apply /path/to/migration/patches/mlr_vla.patch
```

兼容检查先执行 `git apply --check`。所需代码包括独立 `light_aug.py`、`Pi0Config` 字段、NNX 模型的静态配置传递、预处理的批量多相机调用、V2 配置派生及本地数据根目录。如果已有代码冲突，复制独立增强模块，参考 patch 手工合入最小调用改动。对依赖版本、`Pi0.compute_loss`、实际数据工厂和 Orbax checkpoint 管理做对应适配。不要整文件覆盖自定义 V2 文件。

在官方源码快照运行时，需先迁移真实 V2 TrainConfig 与对应的自定义 transforms。现有 V2 工程通常可直接使用原有注册名。标准 DataConfigFactory 必须保留 `base_config.dataset_root` 并将其传到实际 LeRobot dataset metadata 和 dataset 构造器；预检会检查这一点。基线权重加载只接受完整且形状兼容的参数树。LoRA 版本或来源不清楚的权重不能通过本配置直接迁移。

## 依赖与回归

保留官方 `uv.lock` 和现有服务器 JAX/GPU 环境。检查 Python 3.11、JAX 0.5.3、Flax 0.10.2、Orbax 0.11.13 与服务器 V2 版本的差异。最好先在 V2 原始配置验证正常录制观测，再运行新增的本地测试并在真实 V2 输入上试训。验证 WS 客户端看到的相机键、state、action chunk 和语义。
