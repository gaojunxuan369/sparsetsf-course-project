# 本地质量验证记录

验证日期：2026-12-27

| 检查 | 结果 | 说明 |
| --- | --- | --- |
| `pytest -q` | 通过 | 9 passed in 3.15s，修改后复跑通过 |
| `python -m compileall -q src scripts tests` | 通过 | 修改后 Python 文件编译无错误 |
| `python scripts/verify_adaptive_train.py` | 通过 | Complete final experiment matrix: 48 records. |
| `python scripts/report_adaptive_train.py` | 通过 | 正常重建 Adaptive 汇总 |
| `python scripts/analyze_adaptive_gates.py` | 通过 | 正常生成门控诊断结果 |
| `ruff check .` | 通过 | Ruff 0.17.8，自动修复 1 个导入排序问题后复跑通过 |
| `ruff format --check .` | 通过 | Ruff 0.17.8，自动格式化 3 个文件后复跑通过 |
| `black` / `isort` | 已执行 | 已对自有 `src`、`scripts` 和 `tests` 做格式化和导入排序，官方 `vendor` 代码保留原样 |

本文件记录本次修改后的本地验收结果。Ruff 仅用于代码质量检查，不参与模型训练或实验指标计算。
