# AMLworld 排序与语义对照

## 云端 GPU 对照

在仓库根目录运行。先准备 HI-Small 和 LI-Small 的全量处理产物，并用当前版本的验证入口构建特征。旧 21 列特征目录可保留作历史复现，当前加载器要求新版 schema。已有兼容特征时跳过构建命令。若默认验证目录已存在，请在数据配置副本中指定新的 `validation_dir`，并把下方 `--feature-dir` 指向该目录的 `features`。

```bash
export PYTHONPATH=src
python -m mugel.cli validate --config configs/datasets/amlsim_hi_small.json
python -m mugel.cli validate --config configs/datasets/amlsim_li_small.json
python scripts/run_amlworld_ranking.py --dataset hi --device cuda \
  --data-dir data/processed/amlsim_hi_small \
  --feature-dir outputs/data_validation/amlsim_hi_small/features \
  --run-dir outputs/experiments/amlworld_rank/hi_seed42
python scripts/run_amlworld_ranking.py --dataset li --device cuda \
  --data-dir data/processed/amlsim_li_small \
  --feature-dir outputs/data_validation/amlsim_li_small/features \
  --run-dir outputs/experiments/amlworld_rank/li_seed42
```

驱动程序检查首轮抽样序列完全一致，只使用完整验证集选择模型。对照保持 2.5% 训练正例、相同模型宽度、种子和优化步数。残差只读取 AMLworld 适用的 21 列历史特征。若首轮 AP 上升且 Macro-F1 不下降，继续训练残差模型至 3 轮。否则运行 CatBoost 特征诊断，需要事先安装 `pip install '.[paysim-tabular]'`。验证结果、入选 checkpoint 和固定误报预算召回率写入 `comparison.json`。每次运行使用新输出目录。

## SoleAPI 试点、融合与最终测试

在 `configs/tongji.local.json` 配置 SoleAPI 密钥。新版协议仅使用引用 ID，模型配置采用实测支持 Responses 的 `deepseek-v4-flash`，并关闭额外推理输出。该流程会把入选交易和可见历史的结构化证据发送给 SoleAPI。提示词对照时用 `--pilot-ids` 传入上次的 `train_selected_ids.npy`，以相同顺序复测固定交易。

```bash
# CKPT 指向 comparison.json 记录的入选 checkpoint，每个数据集单独运行。
export MUGEL_SEMANTIC_RUN=outputs/experiments/amlworld_semantic/hi_pilot
python -m mugel.cli semantic --phase pilot \
  --config configs/experiments/amlworld_semantic.json --checkpoint "$CKPT"

export MUGEL_SEMANTIC_RUN=outputs/experiments/amlworld_semantic/hi_fit
python -m mugel.cli semantic --phase fit \
  --config configs/experiments/amlworld_semantic.json --checkpoint "$CKPT" \
  --pilot-metrics outputs/experiments/amlworld_semantic/hi_pilot/metrics.json

export MUGEL_SEMANTIC_RUN=outputs/experiments/amlworld_semantic/hi_test
python -m mugel.cli semantic --phase test \
  --config configs/experiments/amlworld_semantic.json \
  --checkpoint outputs/experiments/amlworld_semantic/hi_fit/best.pt
python scripts/verify_xplore_metrics.py outputs/experiments/amlworld_semantic/hi_test --frozen-semantic
```

试点通过条件为 30 笔中至少 90% 可解析、至少 70% 有效。训练、验证和测试各有独立的 512 次请求上限。拟合使用完整验证集的保存预测，在覆盖不足或验证指标未达选择条件时保存原 GNN。若试点未通过，可直接用 `mugel.cli evaluate --split test` 评估排名阶段选出的 GNN。仅在冻结方案后运行测试。测试保存原始和最终分数、阈值、复核所需的标签行与混淆矩阵，以及两个目标是否同时超过。
