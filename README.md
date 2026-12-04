# MuGEL-AML

正式研究以账户为节点、交易为有向边，使用资金流、时间和频率三视图进行交易级异常检测。群组增强、选择性 LLM 评分和有界门控在同一研究主线中。早期交易节点多任务实验在 `legacy/transaction_graph/` 独立复现。

## 运行入口

在仓库根目录使用已装好 PyTorch/PyG 的训练环境。可用 `pip install -e .` 安装，或配置 `PYTHONPATH=src`。运行语义实验时，单独准备 vLLM 服务，训练进程通过 HTTP 调用它。

```bash
python -m mugel.cli prepare --config configs/datasets/amlsim_hi_small.json
python -m mugel.cli validate --config configs/datasets/amlsim_hi_small.json
python -m mugel.cli train --config configs/experiments/graph.json
python -m mugel.cli evaluate --config configs/experiments/graph.json --checkpoint outputs/experiments/amlsim_hi_small/graph/seed42/best.pt
python -m mugel.cli train --config configs/experiments/vllm.json
python -m mugel.cli train --config configs/ablations/no_groups.json
```

准备阶段要求原始目录下存在 `AMLSIM/`、`XPloreML/` 或 `archive/` 对应的原数据。已有预处理产物时跳过 `prepare`，设置配置的 `data_dir` 指向该产物。`data.feature_dir` 可指定现有 21 维特征侧车。需要构建侧车时，在验证配置设置 `build_features: true`。需要启用训练目标采样时附加 `sampling: {"positive_fraction": 0.05, "seed": 42}` 并保持 `limit: 0`，确保验证和测试保留原始时序分布。每次训练或验证使用新的输出目录。

vLLM 的 `semantic.base_url` 设为实际 `/v1` 地址，`semantic.model` 使用服务返回的模型 ID。需要认证时用 `api_key_env` 指定承载密钥的环境变量名。模型服务端和 Python 训练环境可以独立部署。

SoleAPI 实验沿用 `configs/experiments/xploreml_tongji.json` 文件名，通过 `https://soleapi.com/v1/responses` 调用 `deepseek-v4.1-flash`。密钥位置仍是 `configs/tongji.local.json`。在该文件的 `api_key` 字段填写 SoleAPI 签发的密钥。新环境可以先从 `configs/tongji.local.example.json` 复制模板。Git 会忽略本地密钥文件。

```bash
export MUGEL_XPLORE_PROCESSED=/path/to/processed/XploreML
export MUGEL_XPLORE_RUN=outputs/experiments/XploreML/soleapi/seed42
PYTHONPATH=src python -m mugel.cli train --config configs/experiments/xploreml_tongji.json
```

SoleAPI 客户端使用非流式 Responses 请求，让提示词约束 JSON 格式。评分和引用仍走相同的核验流程。

## 复现资料

- [架构、模型接口与 checkpoint](docs/architecture.md)
- [数据特征和难样本采样](docs/data_pipeline.md)
- [迁移记录与验证结果](docs/refactor_report.md)
- [历史交易节点实验](legacy/transaction_graph/README.md)

历史账户实验配置位于 `legacy/config_snapshots/`，用 `python -m mugel.cli train` 执行。归档的历史命令清单仅供追溯。交易节点实验从 `python -m legacy.transaction_graph.train`、`python -m legacy.transaction_graph.evaluate` 或 `python -m legacy.transaction_graph.full_compare` 启动。

```bash
python -m mugel.experiments generate --config configs/experiments/vllm.json --output outputs/ablation_configs
python -m mugel.experiments aggregate --root outputs/experiments --output outputs/reports/experiment_summary.json
python -m unittest discover -s tests -v
python -m unittest discover -s legacy/transaction_graph/tests -v
python -m unittest discover -s legacy -p 'test_*.py' -v
```

运行历史测试需从仓库根目录启动。汇总实验前创建 `outputs/reports`。
