# 数据说明

## Electricity

公开 UCI ElectricityLoadDiagrams20112014 的小时级预测基准版本，采用由 torch_timeseries 文档登记的 CSV 镜像。来源为 https://raw.githubusercontent.com/wayne155/multivariate_timeseries_datasets/main/electricity/electricity.csv 。原始数据主页 https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 。

- 26,304 行，321 个数值变量及一个时间列，缺失值为 0。
- MD5 `a1973ba4f4bed84136013ffa1ca27dc8`，与 torch_timeseries 公开下载器的校验值一致。
- SHA256 `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`。
- 按官方 custom loader 的 70%/10%/20% 时间划分，训练段 18,412 行，验证段 2,632 行，测试段 5,260 行。归一化只拟合训练段，验证和测试输入允许使用先前时间段的历史观测。
- 本地路径 `data/raw/electricity.csv`。原始数据主页已核实采用 Creative Commons Attribution 4.0 International（CC BY 4.0）许可。实验使用 GitHub 公开 CSV 镜像作为下载来源，课程提交保留 UCI 数据集归属、DOI 和来源链接，镜像不作为独立再许可来源。

正式数据不提交到 Git。SparseTSF 官方 README 指向 Autoformer 的公开数据目录，CSV 文件应直接放入 `data/raw/`，例如 `data/raw/ETTh1.csv`。

当前已下载 ETTh1：`https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv`。下载日期为 2026-12-17，SHA256 为 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`，数据形状为 17,420 行、1 个时间列和 7 个数值列，缺失值数量为 0。该文件保存在本地 `data/raw/ETTh1.csv`，不会提交到 Git。

已登记数据主页、下载日期、文件大小、SHA256、CC BY 4.0 许可证、列定义、官方划分、训练集拟合的标准化规则和质量检查。

截至 2026-12-17，对 `Desktop`、`Documents` 和 Anaconda 目录按文件名搜索，没有发现 ETTh1、ETTh2、ETTm1 或官方 Electricity 原始数据。发现的 `Electricity.csv` 位于其他项目的缺失值插补结果目录，不能直接作为本项目基准数据使用。


