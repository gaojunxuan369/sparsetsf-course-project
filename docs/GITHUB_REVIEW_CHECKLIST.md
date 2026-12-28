# GitHub 审核清单

## 队友负责的核对范围

- 检查 `src/sparsetsf/data.py` 的数据读取、时间切分和标准化逻辑。
- 检查 `src/sparsetsf/metrics.py` 的 MSE、MAE 计算和聚合方式。
- 检查 `scripts/summarize_*.py`、`scripts/report_adaptive_train.py` 和 `scripts/verify_adaptive_train.py` 的结果汇总与完整性校验。
- 检查 `scripts/analyze_adaptive_gates.py` 生成的门控诊断结果是否与报告口径一致。
- 根据报告附录 C 补充或确认个人反思和贡献说明。

## 合并前证据

- `ruff check .` 通过。
- `ruff format --check .` 通过。
- `pytest -q` 通过。
- `python -m compileall -q src scripts tests` 通过。
- Adaptive 实验矩阵核验输出 48 条记录。
- Pull Request 中留下审核意见并完成 Approve。

队友应在自己的 GitHub 账号下完成审核。若需要修改文档或评价脚本，应从最新 `main` 创建短分支，使用清晰的 Conventional Commit 提交，再通过 Pull Request 合并。

## 尤凯楠独立复核记录

复核账号：`KKelen129`  
复核对象：PR #1（`chore/final-quality-check`）及最终检查包中的对应结果  
复核日期：2026-12-28

- 数据切分：`src/sparsetsf/data.py` 中 ETTh1 按 8640/2880/2880 切分，Electricity 按 70%/10%/20% 顺序切分；验证和测试输入只向前读取 `seq_len` 历史，不使用未来目标。
- 标准化与指标：均值、标准差仅由训练段计算；MSE 和 MAE 对全部预测元素求均值，汇总脚本使用三种子均值与样本标准差。
- 结果汇总：`summarize_formal.py`、`summarize_electricity.py`、`summarize_matrix.py` 和 `report_adaptive_train.py` 分别从结果 CSV、逐轮日志、配置和 JSON 记录读取数据，没有手工固定指标。
- 矩阵完整性：交付包中 `results/raw/adaptive_train/formal` 有 48 个 `result.json`；`verify_adaptive_train.py` 的唯一键和预期集合对应 2 数据集 × 4 预测长度 × 3 种子 × 2 方法。
- 门控诊断：`state_gate_diagnostics.csv` 共 720 条记录，乘数范围 0.5025—0.6570，均值 0.5559，ETTh1 与 Electricity 的四分位分组均值与报告 5.5 节一致。
- 运行入口与仓库：README 已为 `run_remaining.py` 提供必填参数和独立输出目录，`run_formal_etth1.py` 默认拒绝覆盖已有输出；仓库未跟踪完整原始数据、模型权重、缓存、密钥或 `.env` 文件。
- 检查记录：本地 `ruff check .`、`ruff format --check .`、`python -m compileall -q src scripts tests` 通过；PR #1 的 GitHub Actions `quality` 检查为 Success。

复核结论：数据切分、评价口径、48 条 Adaptive 记录、门控诊断和运行命令与报告一致，同意合并。
