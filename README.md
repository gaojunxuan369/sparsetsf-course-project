# SparseTSF 课程复现与状态感知扩展

本项目复现 ICML 2024 论文 SparseTSF 的长期时间序列预测主张，并在共享跨周期映射前加入状态感知周期门控。主复现比较 SparseTSF、Linear 和 DLinear，扩展模型标识为 `adaptive_state`。

## 论文、代码与数据

- 论文：Lin 等，SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters，ICML 2024
- 官方仓库：https://github.com/lss-1138/SparseTSF
- 官方代码快照：`8cc57a2474cf0b8f35a30f0bcb322a3ebb3097ae`
- 官方代码许可证：Apache-2.0，见 `LICENSE`
- ETTh1：ETDataset 官方仓库，下载地址、SHA256 和划分见 `data/README.md`
- Electricity：UCI ElectricityLoadDiagrams20112014，CC BY 4.0，实验使用公开 CSV 下载镜像，来源和校验值见 `data/README.md`

## 目录

```text
src/sparsetsf/       数据、模型、训练、指标和 CLI
configs/             正式实验和 smoke 配置
scripts/             训练、汇总、绘图和核验脚本
tests/               单元测试、集成测试和 smoke 测试
data/README.md      数据来源、许可、划分和校验值
docs/                环境快照、架构和实验证据索引
results/figures/     可提交图表
results/raw/         本地原始结果目录，提交包只保留必要汇总
```

## 环境要求

推荐使用 Python 3.12.11、PyTorch 2.7.1+cu126 和 CUDA 12.6。实验硬件为 NVIDIA RTX 4060 Laptop 8 GB。`requirements-lock.txt` 记录已验证 Conda `pytorch` 环境的直接依赖版本。它用于复现实验环境，`pyproject.toml` 中的范围依赖用于安装和开发。

## 安装

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

使用 CUDA 训练时，建议使用已验证的 Conda 环境，并确认 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` 输出正确。

## 数据准备

按照 `data/README.md` 下载 ETTh1.csv 和 electricity.csv，放入 `data/raw/`。原始数据不提交 Git。下载后先核对文件大小、哈希值、列数和划分边界，再运行训练。

## 快速验证

```powershell
python -m sparsetsf.cli smoke --config configs/smoke.yaml
pytest -q
ruff check .
ruff format --check .
```

冒烟测试使用合成数据，不需要完整数据集。关键结果复跑命令如下：

```powershell
python scripts/run_formal_etth1.py --output results/recheck/etth1_formal.csv --log-root results/recheck/logs
python scripts/run_remaining.py --dataset electricity --model sparsetsf --output-root results/recheck
python scripts/run_remaining.py --dataset electricity --model linear --output-root results/recheck
python scripts/run_remaining.py --dataset electricity --model dlinear --output-root results/recheck
python scripts/summarize_formal.py
python scripts/summarize_electricity.py
python scripts/summarize_matrix.py
```

状态门控扩展：

```powershell
python scripts/run_adaptive_train.py --pilot --dataset etth1 --output-root results/raw/recheck
python scripts/report_adaptive_train.py
python scripts/verify_adaptive_train.py
python scripts/analyze_adaptive_gates.py
```

重新训练正式单元时必须指定独立输出目录，避免覆盖已有原始结果。`run_formal_etth1.py` 检测到输出文件已存在时会拒绝覆盖，确需替换时显式加入 `--force`。完整训练会受数据规模和 GPU 速度影响，冒烟测试通常只需几分钟，正式矩阵需要更长时间。完整环境、数据位置、关键命令和输出目录见 `REPRODUCTION.md`。

## 主要结果

主复现使用 ETTh1 和 Electricity、四种预测长度以及三个随机种子，共 72 次正式训练。报告中的状态门控扩展保留 24 组同种子配对实验。ETTh1 扩展汇总见 `results/raw/adaptive_train/formal/paired_summary.csv`。Electricity 修复学习率调度后的最新汇总见 `results/raw/adaptive_scheduler_full/formal/summary.csv`。MSE 和 MAE 均按全部预测元素平均，数值越低越好，报告均值和样本标准差。

图表应从 CSV、JSON 和日志重新生成，不手工修改数据点。结果限制包括只覆盖两套小时级数据、三个随机种子，以及扩展结果仍属于开发数据上的验证。

## 团队分工

| 成员 | 负责模块 | 可核查产物 |
| --- | --- | --- |
| 高俊轩 | 技术路线、环境固定、核心模型、训练评测、72 次主实验、状态门控扩展 | 环境清单、训练脚本、主实验日志、Adaptive 模型代码、扩展检查点 |
| 尤凯楠 | 数据与评价模块、结果汇总、运行完整性检查、配对统计、门控诊断、报告统稿 | `data.py`、`metrics.py`、汇总和核验脚本、数据卡、结果分析与引用核对 |

贡献说明以课程报告附录 C 为准，代码和结果文件应通过提交记录对应到上述产物。

## 已知限制

- Electricity 使用公开 CSV 镜像，许可证以 UCI 原始数据页 CC BY 4.0 为准，镜像不作为独立再许可来源。
- 原论文使用五次运行，本项目采用课程要求的三个固定随机种子。
- MACs、峰值显存和独立推理延迟未在正式矩阵中完整复测。
- 扩展尚未在未参与开发的新数据集上独立验证。

## 许可证与第三方来源

本项目新增代码按课程项目用途提供。官方 SparseTSF 代码保留 Apache-2.0 许可证和来源说明。数据集按各自来源许可证使用，具体归属、链接、下载日期和 SHA256 记录在 `data/README.md`。

## 质量检查

```powershell
ruff check .
ruff format --check .
pytest -q
pytest --cov=sparsetsf --cov-report=term-missing
```

CI 工作流位于 `.github/workflows/ci.yml`，Pull Request 模板位于 `.github/PULL_REQUEST_TEMPLATE.md`。提交信息采用 `type(scope): summary` 格式，最终版本使用 `v1.0.0` 标签冻结。
