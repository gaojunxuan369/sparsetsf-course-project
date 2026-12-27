# 代码与实验结果证据索引

最终创新模型为 **状态感知 Adaptive SparseTSF（adaptive_state）**，保留原始 SparseTSF、Linear、DLinear 供公平对照。当前训练模型在每个历史周期上提取相对位置、均值偏差、形态距离、归一化均值、近期趋势、近期波动率六项特征，共享线性门控生成 [-0.5,0.5] 的修正系数，增加 7 个参数。正式模型仅使用输入窗口内的信息。

## 一、结果文件

- `results/raw/main_matrix_summary.csv` 原始复现主表（72 次训练，PatchTST 待定行不属于已完成结果）
- `results/raw/etth1_formal.csv`、`results/raw/electricity_formal_verified.csv` 种子级复现结果。
- `results/raw/adaptive_train/formal/paired_summary.csv` ETTh1 状态模型和原 SparseTSF 的 3 种子均值、标准差及正负收益；Electricity 的最新修复学习率调度结果见 `results/raw/adaptive_scheduler_full/formal/summary.csv`。
- `results/raw/adaptive_train/formal/paired_seeds.csv` 全部 48 个正式对照结果的同种子配对比较。
- `results/raw/adaptive_train/manifest.csv` 活动实验的配置、日志、检查点索引。
- `results/raw/baseline_checkpoints/` 24 份共用主干检查点和训练日志。
- `results/raw/adaptive_train/formal/` 24 个最终模型检查点及指标，以及 24 个主干对照 JSON。
- `results/raw/adaptive_train/formal/state_gate_diagnostics.csv` 与 `state_gate_profiles.png` 最终模型验证集状态门控诊断。
- 队友交付包中的 `historical_evidence/`：北京探索、评分、跨变量、延迟反馈、动态消融、完整时间/步长试跑与正式消融汇总、种子级表、已有分析文档及图表。已淘汰模型代码和独立原始记录在项目外完整 ZIP 归档，活动工程只保留最终创新模型。

## 二、最重要的正式 MSE 结果（三种子均值）

| 数据集 | H | 原 SparseTSF | 最终 Adaptive SparseTSF | MSE降幅 |
|---|---:|---:|---:|---:|
| ETTh1 | 96 | 0.359955 | 0.357809 | +0.596% |
| ETTh1 | 192 | 0.401453 | 0.399737 | +0.427% |
| ETTh1 | 336 | 0.429331 | 0.430434 | −0.257% |
| ETTh1 | 720 | 0.427346 | 0.431549 | −0.983% |
| Electricity | 96 | 0.138558 | 0.138131 | +0.308% |
| Electricity | 192 | 0.151380 | 0.151047 | +0.220% |
| Electricity | 336 | 0.166873 | 0.166328 | +0.327% |
| Electricity | 720 | 0.205802 | 0.205317 | +0.236% |

最终模型 19/24 个配对 MSE 改善、21/24 个配对 MAE 改善。其参数量 152/272/452/932，相应原模型 145/265/445/925。含步长感知的历史消融 14/24 个配对 MSE 和 MAE 改善，已从正式代码移出。ETTh1 与 Electricity 曾参与开发，Weather 尚未独立验证。

## 三、实际工作量

| 阶段 | 独立训练或评价 |
|---|---|
| 原始论文复现 | 72 次正式训练 |
| 北京状态探索 | 18 次基线训练、66 次扩展评价 |
| 贡献评分改进 | 192 条评价 |
| 全变量历史校正与门控 | 24 个共享主干训练、216 条评价 |
| 动态校正进一步探索 | 456 条评价、96 个运行组 |
| 最后一轮端到端模型 | 8 次试跑、48 次新增正式训练；复用 24 个主干对照 |

最后一轮 56 次新增训练共 606 个 epoch、97.9 分钟训练耗时（不含测试）。不同阶段的共享权重评价不计为独立训练。正式模型选定后逐一核对 24 份检查点的新旧预测完全一致，清理后 9 项单元测试通过。历史归档保留全部 1173 个文件并校验 CRC。

## 四、运行与引用

- 代码方法见 `src/sparsetsf/adaptive_model.py`，执行方法见 README。
- 论文主张、基线结果与原文差异参见 `docs/formal_results.md`、`docs/electricity_formal_results.md`。
- 数据来源、版本及校验见 `data/README.md`。原始数据文件不在交付 ZIP 中，按 README 的公开链接下载即可复跑；Electricity 原始数据来源已核实为 UCI CC BY 4.0，GitHub 镜像仅作为下载来源，提交时保留 UCI 归属和链接。
- 贡献矩阵、老师审批和组员实际分工请队友按真实记录补充；AI 辅助声明见 DECLARATION.md。

