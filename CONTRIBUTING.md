# 贡献流程

从最新 `main` 创建短生命周期分支，通过 Pull Request 合并。提交信息采用 `type(scope): summary`，例如 `feat(data): add ETTh1 loader`。提交前运行 `ruff check .`、`ruff format --check .` 和 `pytest -q`。实验改动必须同时记录配置、种子、数据版本和结果影响。
