# 最终工程交接

最终创新模型：Adaptive SparseTSF（adaptive_state），状态感知共享门控，增加 7 个参数。已冻结最终结构及 24 份训练检查点，清理过程逐一比较新旧模型的预测输出，验证完全一致。

- 原论文复现：ETTh1、Electricity；SparseTSF、Linear、DLinear；四跨度、三种子，共 72 次原始训练。
- 最终活动实验：24 个原始主干配对对照与 24 个 adaptive_state 独立训练，共 48 条正式结果。
- 旧路线：北京、历史检索、贡献评分、跨变量、延迟反馈、状态+步长感知等均归档至项目外历史包。历史工作量和消融表见课程报告。
- 正式模型的 24 个配对中 MSE 改善 19 个、MAE 改善 21 个；ETTh1 336/720 有负迁移。
- 最终模型参数数 152/272/452/932，全部低于 1,000。
- 原始基线共享权重在 results/raw/baseline_checkpoints，最终模型结果在 results/raw/adaptive_train/formal。
- 下一步仅为课程提交前核对老师审批、实际团队贡献、第三方数据许可及干净环境复跑。Weather 未做独立验证。

实验材料索引见 docs/experiment_evidence.md。复跑说明见 README.md。
