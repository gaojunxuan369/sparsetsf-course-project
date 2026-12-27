# 贡献与版本记录说明

## 说明

本工程交付时不含原始 Git 历史。当前 Git 历史是在整理交付包时，根据现有文件、实验记录和课程报告重新建立的版本冻结记录。它用于让助教核对文件变化和最终版本，不把重建记录表述为开发阶段已经发生的 PR 或 CI 历史。

## 按课程报告附录 C 的分工

| 成员 | 负责模块 | 可核查产物 |
| --- | --- | --- |
| 高俊轩 | 总体技术路线、官方仓库与环境固定、核心模型、训练评测管线、主复现、状态感知门控扩展 | `src/sparsetsf/models.py`、`src/sparsetsf/adaptive_model.py`、训练脚本、配置、主实验日志、Adaptive 检查点和扩展记录 |
| 尤凯楠 | 数据与评价模块、结果汇总、运行完整性检查、配对统计、门控诊断、事实卡、引用和报告统稿 | `src/sparsetsf/data.py`、`src/sparsetsf/metrics.py`、汇总与核验脚本、数据说明、结果分析和报告材料 |

## 当前可验证记录

- `pytest -q`：9 passed
- `python -m compileall -q src scripts tests`：通过
- `requirements-lock.txt`：记录已验证 `pytorch` 环境的直接依赖版本
- `.github/workflows/ci.yml`：保留课程要求的 CI 配置
- `v1.0.0`：整理后的课程提交包冻结标签

GitHub PR、Issue 和 Actions 运行记录需要在实际远程仓库中产生。当前本地标签不等同于远程 CI 绿色证明。
