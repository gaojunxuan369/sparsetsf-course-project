# GitHub 提交流程

课程规范要求使用稳定的 `main` 分支、短生命周期分支和 Pull Request。提交包不包含原始数据集、缓存或训练中间文件。

在解压后的项目根目录执行：

```powershell
git init -b main
git add .
git commit -m "feat: add SparseTSF reproduction package"
git switch -c chore/final-quality-check
git commit --allow-empty -m "chore: record final quality checks"
```

将远程仓库地址替换为课程仓库后执行：

```powershell
git remote add origin <repository-url>
git push -u origin main
git push -u origin chore/final-quality-check
```

在 GitHub 上从 `chore/final-quality-check` 创建 Pull Request，目标分支选择 `main`。PR 描述中列出 `ruff check .`、`ruff format --check .`、`pytest -q`、`compileall` 和实验核验结果。确认 CI 通过后合并 PR，在合并后的 `main` 上创建并推送最终标签。

```powershell
git switch main
git pull --ff-only
git tag -a v1.0.0 -m "Freeze course submission v1.0.0"
git push origin v1.0.0
```

如果远程仓库已经存在，不要再次执行 `git init`，先从最新 `main` 创建短分支，再复制本提交包内容并提交。
