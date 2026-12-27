# SparseTSF 数据挖掘课程项目交接说明

## 使用方式

在新对话中提供此文件，并要求从当前项目目录继续工作。项目目录为本会话工作区中的 `outputs/sparsetsf-reproduction`，官方仓库快照位于 `work/SparseTSF-official`，两份课程 PDF 全文提取位于 `work/pdf_text`。交接时优先复用现有数据、Conda 环境、训练权重和结果，避免重新训练已经完成的实验。

本项目目标是复现 ICML 2024 SparseTSF 的核心性能/参数效率结论，并做一个有证据、可消融和可复跑的小型创新。用户负责代码和实验，队友参与报告撰写；课程要求成员均有可核查实验或代码贡献，提交前补充实际贡献矩阵。用户倾向有明确研究动机、可视化好看、源数据公开、能在 RTX 4060 本地完成的方案。

## 原始要求与资料

- 桌面「数据挖掘期末项目」目录中的 `2026《数据挖掘》期末课程项目指导书.pdf` 和 `人工智能课程期末项目_Python_GitHub工程代码规范.pdf`。已有全文抽取，按原文件核对。
- 指导书采用 1+2+2+3+1+1 目标结构：一个核心主张、两个数据集、两个基线、三个种子、一次深入分析、一个扩展。报告正文建议 6000–9000 字，必须有公平协议、原文对照、差异诊断、配置、日志、图表、README、贡献声明和 AI 使用说明。
- 原论文：Lin 等，SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters，ICML 2024，https://proceedings.mlr.press/v235/lin24n.html 。原文主表为 Table 2，主表 SparseTSF 使用五次运行，本课程使用三种子 42/3407/2026。
- 官方仓库快照、论文及原始实现的来源核查见 `docs/source_snapshot.md`、`docs/reproduction_plan.md`，此前调研的检索增强论文见 `docs/extension_literature_review.md` 和 `docs/retrieval_cross_variable_extension_plan.md`。已有 RAFT、TS-RAG、SARAF 等对照资料，但没有完成全面首创性核查；预印本正式发表状态亦需核实。

## 已有环境和数据

本地 Windows，NVIDIA GeForce RTX 4060 Laptop GPU 8 GB，使用已有 `pytorch` Conda 环境（Python 3.12，PyTorch 2.7.1+cu126），本地环境已运行成功。`ruff` 在已有 `yolo5` 环境；无需额外安装。完整快照见 `docs/environment_snapshot.md`。

| 数据集 | 变量及任务 | 状态 |
|---|---|---|
| ETTh1 | 全7变量，官方 8640/2880/2880 时间划分，96/192/336/720 | 正式复现和扩展已做 |
| Electricity | 321变量，70/10/20 时间划分，96/192/336/720 | 正式复现和扩展已做 |
| Beijing Multi-Site Air Quality | Aotizhongxin 站，TEMP 单目标，PRES/DEWP/RAIN/WSPM 协变量，24/96小时 | 动机分析和探索实验，已参与算法设计 |
| 合成序列 | 日周期、季节调制、明确48小时外生滞后 | 三种子机制验证 |
| Weather | 21变量，10分钟采样，官方 Weather 基准 | 尚未下载或测试，保留独立验证资格 |

数据在 `data/raw`，文件版本和 SHA256 在 `data/README.md`、北京数据卡。Electricity 用公开镜像，和 Autoformer 原始 Google Drive 文件逐字节一致性及再分发许可证尚待核对。北京 UCI 原始数据与 Weather 为两个不同数据集。

## 第一阶段：论文正式复现（已完成）

`results/raw/main_matrix_summary.csv` 含 ETTh1/Electricity 的 72 个训练运行（两个数据集、三个模型、四预测长度、三种子）。模型为 SparseTSF、官方风格 Linear、DLinear；训练日志在 `results/raw/logs`。PatchTST 原先计划为强基线，但 Electricity 太慢，用户明确暂缓。不要擅自重新运行。

| 数据集/方法 | 96 | 192 | 336 | 720 |
|---|---:|---:|---:|---:|
| ETTh1 SparseTSF | 0.359955 | 0.401453 | 0.429331 | 0.427346 |
| ETTh1 Linear | 0.382645 | 0.421036 | 0.450407 | 0.501739 |
| ETTh1 DLinear | 0.399328 | 0.440506 | 0.473399 | 0.526071 |
| Electricity SparseTSF | 0.138558 | 0.151380 | 0.166873 | 0.205802 |
| Electricity Linear | 0.138230 | 0.152836 | 0.169245 | 0.204279 |
| Electricity DLinear | 0.141695 | 0.157903 | 0.174837 | 0.211371 |

以上三种子平均 MSE。Linear 指学习得到的全连接线性预测层，不是线性插值。SparseTSF 在两个数据集的主张得到部分支持，它的参数量为 145/265/445/925，但训练时间不总优于 Linear。原论文数值和 MSE/MAE 标准差等详见 `docs/formal_results.md`、`docs/electricity_formal_results.md`。论文主表的 Linear 没有原文对应行。

## 第二阶段：创新动机与第一版（已完成）

用户提出「从历史相近值中选择有预测贡献的样本，同时区别冬夏相同温度、不同未来趋势，并加入跨变量滞后」。在北京数据集分析了季节变化、同温不同趋势和跨变量滞后，相关图位于 `results/figures/beijing`。18 个基线训练与 66 个扩展配置评估已保留。

| 北京单目标测试 MSE | 24h | 96h |
|---|---:|---:|
| Linear | 0.086746 | 0.129499 |
| SparseTSF | 0.106120 | 0.132246 |
| 状态感知检索 | 0.091149 | 0.121077 |
| 旧贡献评分 | 0.101243 | 0.131692 |
| 完整第一版 | 0.100472 | 0.129638 |
| 完整第一版去贡献评分 | 0.090924 | 0.119968 |

发现旧评分损害状态检索效果。第一版候选独立 MSE 收益监督与最终多样本加权收益不一致，硬筛选丢失互补样本。北京已用于设计，不再作为最终独立测试集。细节见 `docs/beijing_extension_results.md` 和 `results/raw/beijing/strict/extension/summary_with_gain.csv`。

## 第三阶段：贡献评分与合成滞后实验（已完成）

`src/sparsetsf/utility_v2.py` 引入查询内中心化贡献、状态距离先验及验证集联合选择评分权重/残差校正强度。`scripts/run_utility_v2.py` 与 `scripts/report_utility_v2.py` 保存 192 条实验结果，根目录 `results/raw/utility_v2`。北京这轮仅报告验证集诊断。合成数据 24/96 小时跨变量 MSE 由 0.630731/0.630754 降至 0.023064/0.327089，准确识别已知 48 小时滞后，检索在合成数据上验证权重为零。ETTh1 OT 单变量仍负迁移，Electricity 前五变量单目标部分改善。单目标数值不能与全变量主表混用。完整分析见 `results/raw/utility_v2/analysis.md`。

## 第四阶段：全变量动态门控（已完成，当前最稳定版本）

`src/sparsetsf/adaptive_retrieval.py`、`scripts/run_adaptive_full.py`：重新训练并保存 24 组 SparseTSF 主干检查点。基于过去168小时状态及近期24小时变化重排历史候选；验证段分两半，查询置信度按状态距离和候选分歧缩小校正；跨变量使用训练期稀疏非自身滞后；最后以延迟反馈限制校正，预测起点只使用已经完全观测的历史预测区间误差。

共 216 条评价结果，9 变体、八组数据集/长度、三个种子。完整版本 `score_causal_cross` 在24个配对种子 MSE 均降低；ETTh1 平均 MAE 在192步略升，不能保证统计显著。两个数据集均参与过方法开发，结果属探索性。

| 数据集 | H | 原 SparseTSF | 完整延迟反馈 | MSE下降 |
|---|---:|---:|---:|---:|
| ETTh1 | 96 | 0.359955 | 0.359213 | 0.206% |
| ETTh1 | 192 | 0.401453 | 0.401158 | 0.074% |
| ETTh1 | 336 | 0.429331 | 0.429125 | 0.048% |
| ETTh1 | 720 | 0.427346 | 0.426032 | 0.307% |
| Electricity | 96 | 0.138558 | 0.137477 | 0.780% |
| Electricity | 192 | 0.151380 | 0.150585 | 0.525% |
| Electricity | 336 | 0.166873 | 0.166126 | 0.448% |
| Electricity | 720 | 0.205802 | 0.204715 | 0.528% |

关键产物：`docs/adaptive_full_experiment.md`，`results/raw/adaptive_full/{summary.csv,all_seeds.csv,manifest.csv,paired_seed_deltas.csv,paper_comparison.csv,ablation_full.png}`。每个数据集/长度/种子目录有 `best.pt`、`epochs.csv`、`config.json`、校准与测试 JSON。这个版本目前是下一步独立验证的候选，若改进版不能稳定胜过它，应冻结该版本或先改变研究方向，而不是继续按开发测试集挑参数。

## 第五阶段：动态跨变量与评分进一步优化

新增四组方案，均复用上述 24 份全变量冻结主干与原始训练日志，三种子、四长度、两个数据集。每组保留独立配置、诊断及评价 JSON；失败实验也不得覆盖或丢弃。

| 方案目录 | 实现及设计 |
|---|---|
| `results/raw/dynamic_extension` | `scripts/run_dynamic_extension.py`，历史主干残差迁移，多个源变量滞后、预测协变量前向外推，延迟滚动岭回归 |
| `results/raw/residual_feedback` | `scripts/run_residual_feedback.py`，成熟误差匹配历史贡献，利用已实现的自身/其他变量近期预测残差，滚动岭回归与二级门控 |
| `results/raw/bias_feedback` | `scripts/run_bias_feedback.py`，区间成熟误差的滚动偏差估计和同类变量偏差迁移 |
| `results/raw/validated_adapter` | `scripts/run_validated_adapter.py`，前65%训练历史库，训练末段拟合残差权重，两段验证共同筛选，局部有符号跨变量相关性；测试无参数更新 |

最终汇总入口 `scripts/report_dynamic_optimization.py`，产物 `results/raw/dynamic_optimization` 的 `all_seeds.csv`、`summary.csv`、`manifest.csv`、`comparison.png`。实际已完成全部 456 条指标、96 个运行组、所有配置均为三个种子；每条全变量评价点数已核对，主干检查点与训练日志均存在。15 项测试通过，八个本轮新增 Python 文件通过 Ruff 检查。各方案均共享之前训练的主干，因此本轮是冻结主干后的后处理消融，不是额外96次主干训练。

### 最后一轮结果（全部三种子平均 MSE）

| 数据集 | H | SparseTSF | 新历史评分 | 动态跨变量 | 联合模型 |
|---|---:|---:|---:|---:|---:|
| ETTh1 | 96 | 0.359955 | 0.359260 | 0.360866 | 0.361085 |
| ETTh1 | 192 | 0.401453 | 0.400876 | 0.401523 | 0.401481 |
| ETTh1 | 336 | 0.429331 | 0.429166 | 0.429146 | 0.429087 |
| ETTh1 | 720 | 0.427346 | 0.428763 | 0.427133 | 0.428023 |
| Electricity | 96 | 0.138558 | 0.137702 | 0.138477 | 0.138145 |
| Electricity | 192 | 0.151380 | 0.150325 | 0.151303 | 0.150790 |
| Electricity | 336 | 0.166873 | 0.164890 | 0.166814 | 0.165559 |
| Electricity | 720 | 0.205802 | 0.199187 | 0.205757 | 0.200128 |

前三轮的完整方法整体未超越上一阶段保守门控，尤其直接用源变量预测轨迹拟合动态回归，ETTh1 192 小时 MSE 恶化 30.22%；成熟反馈二级门控在 Electricity 720 小时改善 1.045%，但其他长度不稳定；成熟历史偏差方法整体负迁移。第四轮在 Electricity 上确认历史残差检索具有长预测收益，四长度分别下降 0.618%、0.697%、1.189%、3.214%，联合模型分别下降 0.298%、0.390%、0.788%、2.757%。两种模型在 Electricity 12 个对应种子 MSE/MAE 均改善。ETTh1 的历史分支在前三长度改善很小，720 小时下降为负（MSE 上升0.331%）；联合模型在96/192/720步仍略退化。动态跨变量分支贡献微弱，不能声称解决跨变量建模。

最后一轮 `validated_history` 是 Electricity 长预测的有价值候选，优先与上一阶段更稳定的 `score_causal_cross` 做独立验证；两者目前均是开发数据上的选择。若最终实验需要只冻结一个新方法，应在 Weather 测试前明确选择规则及方法，例如以长预测为目标预先指定 `validated_history`，并保留 `validated_joint` 消融和原始 SparseTSF 对照。勿将不同开发数据集最佳变体拼成一个虚构方法。Weather未开跑，用户可在新对话决定是否继续这一方向或改用训练式跨变量预测头。

## 下一步：Weather 独立验证及项目收尾

**重要配置修正：** Weather 的物理日周期为144个10分钟采样点，但官方实际模型 `period_len=4`，绝不能把144直接用于 SparseTSF 主干。官方脚本 `work/SparseTSF-official/scripts/SparseTSF/linear/weather.sh` 明确：`features=M`、`seq_len=720`、`pred_len=96/192/336/720`、`period_len=4`、`model_type=linear`、`enc_in=21`、`train_epochs=30`、`patience=5`、`batch_size=256`、`learning_rate=0.02`、custom 数据加载器。使用官方 70/10/20 划分及训练集标准化，先核实数据源、许可证和哈希。

现有 `src/sparsetsf/data.py` 只支持 ETTh1/Electricity；需增加 Weather/custom 支持。`adaptive_retrieval.py` 存在24、168、8766等小时数据写死参数；Weather 必须将主干 period_len=4 和物理日历周期144分离，按时间戳或采样频率计算日/周/年相位、滞后及反馈窗口。现有动态 runner 也有小时参数，请在接触 Weather 测试集前冻结迁移规则和方法选择，避免测试后调参。Weather尚未开展实验，也不应将北京的数据称为 Weather。

若进一步追求更大提升，优先考虑新研究假设：跨变量应针对主干残差的稳定条件依赖而非原序列相关性，或者将多变量关系直接学习进训练中的预测头，改变冻结主干后处理的限制。与当前方案对比，需要严格控制参数、训练预算及历史信息可用性，并保留负结果。不要把尚无实验的机制写成已经取得收益。

报告收尾事项：补齐实际团队贡献矩阵、老师审批及第三方数据许可、最终 GitHub 分支/PR/CI、版本冻结、全仓 Ruff 历史问题、干净环境复跑等。AI 声明已更新第一部分扩展，后续须继续如实登记。用户决定本次最后一轮结果若仍无明显改善，则开启新对话继续或更改创新路线。

## 第六阶段：状态感知跨周期端到端学习（已完成）

新增 `src/sparsetsf/adaptive_model.py` 和 `scripts/run_adaptive_train.py`。历史 720 点按原周期重排，六项状态特征决定历史周期乘数。联合时间模块利用近期与远期预测位置的两个门控端点，仅增加 14 个共享参数；状态感知消融增加 7 个参数。跨变量模型通过训练集周期增量相关性选择两个邻居和滞后，再端到端学习状态感知校正。

按用户决定，8 次试跑后正式模型只保留时间模块，跨变量与联合试跑完整留档。正式矩阵 72 条记录齐全（24 份既有主干对照、24 次状态感知、24 次状态–步长联合感知）。本轮共新增 56 次训练、606 个 epoch、97.9 分钟训练时间（不含测试）。17 项测试通过，新增六个 Python 文件通过 Ruff。验证集门控诊断覆盖两数据集、96/720 各三种子。

状态感知版本 24 个配对中 MSE 改善 19 个、MAE 改善 21 个；状态–步长联合版本均为 14 个。两种均在 Electricity 四种长度和 ETTh1 96/192 上降低三种子平均 MSE，在 ETTh1 336/720 上退化。建议课程汇报候选为仅状态感知版本（最大 932 参数），完整步长感知作为消融，保留负结果。此选择发生在开发数据上；Weather 尚未独立验证。

所有结果、公式、工作量、配对表见 `docs/adaptive_train_results.md` 和 `results/raw/adaptive_train/`。可复跑入口为 `scripts/run_adaptive_train.py`，报告入口为 `scripts/report_adaptive_train.py`。
