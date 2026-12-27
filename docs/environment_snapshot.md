# 环境快照

记录时间：2026-12-17。

| 项目 | 当前值 |
| --- | --- |
| 操作系统 | Windows |
| 系统 base Python | 3.12.7 |
| 系统 base PyTorch | 2.13.0+cpu |
| 推荐 Conda 环境 | `pytorch`，Python 3.12.11 |
| 推荐 PyTorch | 2.7.1+cu126 |
| CUDA 可用性（`pytorch` 环境） | `True`，1 张 GPU |
| GPU 硬件 | NVIDIA GeForce RTX 4060 Laptop GPU，8,188 MiB |
| 驱动 | 566.07 |

系统 base 环境安装的是 CPU 版 PyTorch，但本机已有可用的 `pytorch` Conda 环境，包含 CUDA 12.6 的 PyTorch 2.7.1，并能识别 4060。正式实验优先复用该环境，不重复安装框架。`torchcp311` 也可用，版本为 Python 3.11.14、PyTorch 2.4.0+cu121。
