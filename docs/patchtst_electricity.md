# Electricity 与 PatchTST 补充实验

PatchTST 的 backbone、位置编码和 RevIN 来自 `work/SparseTSF-official/layers` 的官方快照，并在 `src/sparsetsf/vendor` 保存来源许可证。调整包内导入路径，模型主体维持官方实现。配置采用 patch 16、stride 8、3 层、16 heads、d_model 128、d_ff 256、dropout 0.2、RevIN 开启、共享预测头。统一输入长度 720、四个预测长度、三个种子，最多 30 epoch、验证集 patience 5。PatchTST 使用 0.0001 学习率（参考 PatchTST 官方 Electricity 脚本），batch size 依据显存测试采用 ETTh1 8、Electricity 1，属于本项目资源适配协议。原论文 PatchTST 的训练预算及部分参数有差异，报告需注明。

完整剩余实验命令（项目根目录，先安装 editable package 或设置 PYTHONPATH=src）。每个命令生成独立 CSV 和日志，可跳过已有完成记录。

```bash
python scripts/run_remaining.py --dataset etth1 --model patchtst
python scripts/run_remaining.py --dataset electricity --model sparsetsf
python scripts/run_remaining.py --dataset electricity --model linear
python scripts/run_remaining.py --dataset electricity --model dlinear
python scripts/run_remaining.py --dataset electricity --model patchtst
```

GPU 测试：ETTh1 batch 8、Electricity batch 1 的前向和反向通过；Electricity 10 个训练步的平均约 0.118 秒，峰值 PyTorch 分配显存约 1.49 GiB。由于每轮约 17,597 个训练窗口，单轮估算约 35 分钟，正式估算还需计入验证和其他开销。完整矩阵建议使用服务器资源，保留同一数据及评价协议。
