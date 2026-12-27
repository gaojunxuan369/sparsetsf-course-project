# SparseTSF 扩展研究调研与选题

调研范围为 2025–2026 年正式发表的 ICML、ICLR、NeurIPS 等会议论文。原始 SparseTSF 为 ICML 2024，期刊扩展版为 TPAMI 2026（2025 年在线发表）。本文件提出可检验的课程创新假设，等待诊断实验和消融确认。

## 1. 现有结果及原模型局限

已完成 ETTh1、Electricity 两个数据集上 SparseTSF、Linear、DLinear 的 72 次正式实验。SparseTSF 在 Electricity 四个预测长度的 MAE 均较低，96 和 720 步的 MSE 则略高于 Linear。这提供了进一步检查模型结构边界的动机，具体失败机制仍需实验确认。

原始 SparseTSF 采用固定周期下采样、共享跨周期线性映射和通道独立预测。论文 §5.1 和附录 C 已讨论超长周期和多周期问题，Weather、ETTm1/ETTm2、Traffic 已用于原文相关分析。官方现行仓库也包含 SparseTSF/MLP，所以单纯用 MLP 替换线性层、改变固定周期或增加原论文已有数据集，仅作为既有方法复现或参数分析。

来源：[ICML 2024 原文](https://proceedings.mlr.press/v235/lin24n.html) · [论文全文](https://openreview.net/pdf?id=54NSHO0lFe) · [TPAMI 扩展](https://ieeexplore.ieee.org/document/11141354/) · [官方仓库](https://github.com/lss-1138/SparseTSF)

## 2. 近两年正式发表论文

| 论文 | 会场 | 对本项目的启发 | 论文和开源代码 |
| --- | --- | --- | --- |
| Temporal Query Network for Efficient Multivariate Time Series Forecasting（TQNet） | ICML 2025 | 周期查询与跨变量关系，SparseTSF 同一团队的后续研究。须警惕直接移植注意力的重合。 | [论文](https://proceedings.mlr.press/v267/lin25e.html) · [代码](https://github.com/ACAT-SCUT/TQNet) |
| TimeBase: The Power of Minimalism in Efficient Long-term Time Series Forecasting | ICML 2025 | 低秩基底和周期级预测，参数和计算效率的参考。 | [论文](https://proceedings.mlr.press/v267/huang25az.html) · [代码](https://github.com/hqh0728/TimeBase) |
| TimeBridge: Non-Stationarity Matters for Long-term Time Series Forecasting | ICML 2025 | 短期扰动和长期跨变量关系应区别处理，为漂移诊断提供依据。 | [论文](https://proceedings.mlr.press/v267/liu25cb.html) · [代码](https://github.com/Hank0626/TimeBridge) |
| CMoS: Rethinking Time Series Prediction Through the Lens of Chunk-wise Spatial Correlations | ICML 2025 | 非常轻量的分块相关关系混合，说明跨通道模块可控制复杂度。 | [论文](https://proceedings.mlr.press/v267/si25a.html) · [代码](https://github.com/CSTCloudOps/CMoS) |
| MoFo: Empowering Long-term Time Series Forecasting with Periodic Pattern Modeling | NeurIPS 2025 | 周期对齐与周期偏移建模，提示简单周期调制已有研究。 | [论文](https://papers.nips.cc/paper_files/paper/2025/hash/7a99ad21706dec5b28f9ad715e12197f-Abstract-Conference.html) |
| PhaseFormer: From Patches to Phases for Efficient and Effective Time Series Forecasting | ICLR 2026 | 相位 token 和轻量跨相位路由，约千参数级。 | [论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0dfa4b8a2eda4521992e2e1672001e2c-Abstract-Conference.html) · [代码](https://github.com/neumyor/PhaseFormer_TSL) |
| PHAT: Modeling Period Heterogeneity for Multivariate Time Series Forecasting | ICLR 2026 | 动态周期、变量周期异质性和分桶注意力，说明自适应周期方向已有紧密相关工作。 | [论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/dbb5180957513805ebeea787b8c66ac9-Abstract-Conference.html) |
| CoRA: Boosting Time Series Foundation Models for Multivariate Forecasting through Correlation-aware Adapter | ICLR 2026 | 静态/动态低秩通道相关适配器，直接使用低秩通道混合需要区分其机制。 | [论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ae3e173398d6e43fea63cbcc16fbaa98-Abstract-Conference.html) · [代码](https://github.com/decisionintelligence/CoRA) |
| SynTSBench: Rethinking Temporal Pattern Learning in Deep Learning Models for Time Series | NeurIPS 2025 Datasets and Benchmarks | 可控机制测试，包括周期、趋势、噪声及已知跨变量滞后，为失败案例和可解释实验提供证据。 | [论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d60361f3d0021c76626b2597957261d6-Abstract-Datasets_and_Benchmarks_Track.html) · [代码](https://github.com/TanQitai/SynTSBench) · [数据](https://huggingface.co/datasets/TanQT24/SynTSBench) |
| It’s TIME: Towards the Next Generation of Time Series Forecasting Benchmarks | ICML 2026 | 新采集数据及基于序列特征的分析，适合进一步选择一个真实弱周期或异质周期任务。原榜单为零样本协议。 | [论文](https://proceedings.mlr.press/v306/qiao26g.html) · [代码](https://github.com/zqiao11/TIME) · [数据](https://huggingface.co/datasets/Real-TSF/TIME) |

## 3. 两条创新路线

PHAT 正式论文附录 D.6 的表 8 提供了实际的失效诊断证据。下列数字是该研究协议下各预测长度的平均 MAE，越低越好。

| 数据 | SparseTSF | PHAT | 场景 |
| --- | ---: | ---: | --- |
| ETTh | 0.400 | 0.400 | 相对周期稳定 |
| ILI | 1.556 | 0.758 | 变量间周期异质 |
| CzeLan | 0.303 | 0.245 | 变量间周期异质 |
| NASDAQ | 0.858 | 0.646 | 周期结构不明显 |
| Synthetic | 0.339 | 0.243 | 混合周期 |

来源：[PHAT 正式论文附录 D.6 表 8](https://openreview.net/pdf?id=lr4RlISR6x#page=26)。这些结果是外部研究证据，需在项目自己的统一协议下重新训练后确认。

| 路线 | 核心问题 | 候选方法 | 优先级 |
| --- | --- | --- | --- |
| 新数据暴露通道独立瓶颈 | 某变量的过去能预测另一变量，但 SparseTSF 独立处理每个变量 | 训练期误差驱动的稀疏滞后跨通道残差校正，限制校正通道数和参数预算 | 第一 |
| 原结构改进 | 周期稳定性降低时，固定相位连接的预测能力可能下降 | 当前窗口周期置信度驱动的轻量低秩非周期残差分支 | 第二 |

### 第一推荐：稀疏滞后跨通道残差校正

在 SparseTSF 输出上增加参数受控的轻量校正项。利用训练集内部时间顺序滚动预测的残差和其他通道的历史滞后观测，筛选最多 k 个能解释目标预测误差的邻居。回归权重由训练集估计，邻居数、滞后范围和正则化强度根据验证集选择。预测时，对于预测步 h，只允许使用满足 t+h-lag≤t 的观测。对无足够证据的通道和预测步，校正取零。

该设计的具体课程贡献是假设检验、误差驱动邻居选择、可用历史约束与稀疏参数预算的组合。TQNet、CMoS、CoRA 等均与其密切相关，仍需进一步查新才能主张学术首创。

### 第二推荐：周期置信度引导的非周期残差

历史窗口中计算 ACF、相邻周期相似性和周期强度，用小型可学习或确定性门控控制低秩趋势残差修正。设置稳定周期、周期漂移、周期叠加和无周期的诊断场景，验证较弱周期下误差是否降低，以及稳定周期上是否保留精度。PHAT、MoFo、PhaseFormer 与多尺度门控方法已涉及相邻问题，课程重点应放在明确定义的失败场景和机制验证。

## 4. 建议的数据与最小实验

| 阶段 | 数据 | 比较方法 | 输出 |
| --- | --- | --- | --- |
| 诊断 | SynTSBench 已知滞后结构，选择 Lag24 或 Lag48；另用周期独立对照 | SparseTSF、Linear/DLinear、简单已知滞后参考 | 各通道误差、残差与滞后相关图 |
| 验证创新 | 同一合成结构，预先固定训练/验证/测试及预测长度（例如 12、24，确保长度适合滞后机制） | 原模型、稀疏残差模型、随机邻居/仅自身残差/静态邻居等对照 | 三种子 MSE、MAE、参数量，消融和滞后选择 |
| 真实数据 | ETTh1 作为低维真实系统，必要时从 TIME 选择一项真实任务（例如 Water_Quality_Darwin/15T） | 同上，先诊断训练数据中的残差及滞后关系 | 真实任务结果、误差来源、负结果和局限 |
| 回归检查 | Electricity 已完成原始结果，选择小规模独立验证配置 | 原方法与校正版 | 验证弱收益场景和新增成本 |

SynTSBench 的公开数据卡明确列出 FeatureA_WhiteNoise 与 FeatureB_Lag24/48 等可控构造，适用于识别预测信息是否来自其他通道。TIME 是零样本基础模型评估 benchmark，本项目如在其数据上训练，必须单独注明监督学习划分，不能直接宣称超越其零样本排行榜。Weather 可作为原论文研究范围内的额外对照。

TIME 的小时级真实候选还包括新加坡 PM2.5（SG_PM25/H）和东北中国风速（NE_China_Wind/H），两者的官方预测长度均为 24、72、168。前者 CSV 约 1.86 MB，后者目录约 864 KB，适合本地资源。先从训练集计算周期强度和跨变量滞后证据，才确定是否纳入。数据下载定位见 [SG_PM25](https://huggingface.co/datasets/Real-TSF/TIME-ProcessedCSV/tree/main/SG_PM25/H) 和 [NE_China_Wind](https://huggingface.co/datasets/Real-TSF/TIME-ProcessedCSV/tree/main/NE_China_Wind)，使用前核对许可证。

SynTSBench 论文跨变量任务原设 L=96、H=96，可额外采用 H=24/48 的诊断子任务，也可保留 H=96 并按目标预测步是否拥有可用滞后历史分别报告误差，以分析方法的适用边界。

正式训练前需固定主假设、数据来源和许可、划分与校验值、候选超参数、停止规则和判据。使用训练集和验证集进行筛选，测试集一次性评估冻结方案。保留所有种子、失败实验、逐轮日志、配置、参数量和训练耗时。负结果用于界定适用范围。
