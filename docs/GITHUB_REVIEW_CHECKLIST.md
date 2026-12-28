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
