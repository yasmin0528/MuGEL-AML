# 历史交易节点实验

该实验线保留原 `TransactionDataset`、交易图 GNN、候选风险与成员归属联合训练、原评估及 checkpoint 格式。它复用 `mugel.data` 的标准化数组、历史索引、以及共享指标。正式账户图不导入本目录。

在仓库根目录运行归档入口。数据路径用 `--data-root` 显式指定。示例：

```bash
python -m legacy.transaction_graph.train --dataset amlsim_hi_small --data-root data/processed --stage 1 --smoke --run-dir outputs/legacy/stage1
python -m legacy.transaction_graph.evaluate --checkpoint outputs/legacy/stage1/best.pt --split test
python -m unittest discover -s legacy/transaction_graph/tests -v
```

`python -m legacy.transaction_graph.full_compare` 另外需要 `psutil`。原输出目录、权重和日志均原地保留。旧 README 和配置留在 `legacy/` 中供追溯。历史脚本里的绝对路径按复现机器的实际位置覆盖。
