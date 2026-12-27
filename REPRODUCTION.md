# 复现说明

## 环境

- Python 3.12.11
- PyTorch 2.7.1+cu126
- CUDA 12.6（使用 GPU 训练时）
- 依赖安装：`python -m pip install -e ".[dev]"`

## 数据

按照 `data/README.md` 下载 `ETTh1.csv` 和 `electricity.csv`，放入 `data/raw/`。下载后核对文件大小、SHA256、列数和划分边界。

## 快速检查

```powershell
python -m sparsetsf.cli smoke --config configs/smoke.yaml
python -m compileall -q src scripts tests
pytest -q
ruff check .
ruff format --check .
```

## 关键复跑命令

以下命令会写入独立的 `results/recheck/` 目录，避免覆盖提交包中的原始结果。

```powershell
python scripts/run_formal_etth1.py --output results/recheck/etth1_formal.csv --log-root results/recheck/logs
python scripts/run_remaining.py --dataset electricity --model sparsetsf --output-root results/recheck
python scripts/run_remaining.py --dataset electricity --model linear --output-root results/recheck
python scripts/run_remaining.py --dataset electricity --model dlinear --output-root results/recheck
```

Adaptive 结果核验和诊断命令如下：

```powershell
python scripts/verify_adaptive_train.py
python scripts/report_adaptive_train.py
python scripts/analyze_adaptive_gates.py
```

正式矩阵训练时间取决于 GPU、批大小和早停轮数。冒烟测试用于分钟级链路检查，正式 ETTh1 与 Electricity 矩阵属于长时间任务，运行前应保留独立日志和输出目录。

## 输出

- 主实验 CSV 和训练日志位于 `results/raw/`。
- Adaptive 结果、配置、检查点和逐轮日志位于 `results/raw/adaptive_train/`。
- 汇总表和诊断图由 `scripts/` 下的脚本从原始 CSV、JSON 和日志生成。
- 图表和报告中的数字必须来自这些原始结果，禁止手工修改数据点。

## 项目新增与修改

本课程项目在官方 SparseTSF 结构基础上新增或修改了 `src/sparsetsf/adaptive_model.py`、训练与核验脚本、配置文件、测试、结果汇总脚本及 `docs/` 中的实验说明。官方来源、许可证和版本快照见 `docs/source_snapshot.md` 与 `LICENSE`。
