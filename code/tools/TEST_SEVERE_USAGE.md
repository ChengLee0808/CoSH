# severe_simu 测试脚本使用说明

本脚本须在 CoSH-256 项目和已有 Ubuntu CUDA 环境中运行。默认部署根目录：
`/home/welab/eukdb8t/eukdb/cosh-training-20261201`。

## 测试默认 5 个留出样本

```bash
cd /home/welab/eukdb8t/eukdb/cosh-training-20261201/code
bash tools/test_severe.sh
```

默认 GPU 1，batch=1，样本为 9001、9002、9003、9004、9005。现有 train 在 GPU 0 继续运行。
运行前用 `nvidia-smi` 确认 GPU 1 空闲。脚本不停止训练进程，也不更改训练参数或覆盖训练检查点。

## 指定另 5 个样本

```bash
bash tools/test_severe.sh --ids 9006 9007 9008 9009 9010
```

训练集为按文件编号排序的前 90%（1..9000），留出集为 9001..10000。脚本按实际数据划分验证所选 ID；训练样本或重复 ID 会报错退出。后续可以重复测试同一组样本作模型对比，每次都会生成新记录。

## 使用另一张 GPU

```bash
COSH_TEST_GPU=2 bash tools/test_severe.sh --ids 9001 9002 9003 9004 9005
```

## 使用本次测试已留存的检查点

```bash
bash tools/test_severe.sh \
  --checkpoint-dir /home/welab/eukdb8t/eukdb/cosh-training-20261201/tests/test_20261201T202833590838/checkpoint_snapshot/severe_simu_phase25 \
  --ids 9001 9002 9003 9004 9005
```

不传 `--checkpoint-dir` 时使用训练目录中 latest 的独立副本，记录 iter.txt 和 SHA-256；传入历史测试的 snapshot 可固定模型权重进行对比。随机种子默认 1234，可用 `--seed` 指定；CUDA 运算未强制确定性，不承诺逐位相同。

## 输出与追溯

每次结果保存到 `<root>/tests/test_时间戳/`：

- `manifest.json`：状态、样本编号、原数据路径、服务器路径、样本哈希、检查点哈希及训练步数、随机种子、运行命令、指标和输出哈希。
- `checkpoint_snapshot/`：本次使用的 G、Corr 权重与参数的独立副本。
- `sample_编号.mat`：prediction_rad、target_rad、error_rad、input_intensity。
- `sample_编号_prediction_rad.tiff`：float32 预测相位，单位 rad。
- `sample_编号.png`：输入、真值、预测、误差对比图。
- `metrics.csv`：每个样本的 RMSE、MAE、平均偏差（rad）和 RMSE（waves）。

总记录追加到 `<root>/tests/test_history.jsonl`，包括 started/completed/failed 状态，原记录保留。每次运行会保存约 175 MB 检查点副本。

相位固定除以 25 rad 输入训练空间，预测乘以 25 恢复 rad；没有逐图 Min-Max 或 RMS 相位归一化。指标按全图计算，不做瞳孔掩膜或活塞项去除。

## 直接运行 Python

```bash
/home/welab/eukdb8t/eukdb/cosh-training-20261201/venv/bin/python \
  tools/test_severe_traced.py \
  --root /home/welab/eukdb8t/eukdb/cosh-training-20261201 \
  --gpu 1 --ids 9001 9002 9003 9004 9005
```
