# 账户主线统一与迁移记录

## 重构前审查

原实现的账户模型与交易节点模型共有 `data/`、损失及指标文件。账户主线从 `proposal.py` 取快照，原型预先构造的视图、候选和聚合随后被正式数据集替换。`research/model.py` 同时放置了视图、群组、初始分类、语义残差和自监督，`research/semantic.py` 混合业务证据与 HTTP/cache。旧命令与配置分散，研究主线缺少冻结 checkpoint 的独立评价入口和账户 PyG 批处理接口。

本地创建 `refactor/account-research`，起点为 `21e0b58`。此前未提交的工程特征、采样和数据报告代码均已纳入迁移。重构前恢复点保存了源码、配置、测试和状态清单。原始数据、未跟踪的上游参考资料、已有模型权重和运行日志原地保留。

后续清理永久移除了四个重复命令包装、只用于旧命令的 `research` 包、七个无用占位文件和 Python 字节码缓存。历史实现仍可通过 `legacy.transaction_graph` 的模块入口运行。无法读取的 `outputs/tmp62vgfsu5` 未判定为可删除。

## 代码目录

忽略 Python 缓存、凭据文件和大体积数据产物。归档消融 JSON 按原目录保留。

```text
MuGEL-AML/
├── README.md  pyproject.toml  requirements.txt  .gitignore  .gitattributes
├── src/mugel/
│   ├── __init__.py  cli.py  config.py  experiments.py
│   ├── data/
│   │   ├── __init__.py  preprocess.py  labels.py  audit.py  index.py
│   │   ├── account_snapshot.py  account_graph.py  dataset.py  collate.py
│   │   └── features.py  sampling.py  validation.py
│   ├── models/
│   │   └── __init__.py  encoder.py  group.py  semantic.py  fusion.py  model.py
│   ├── training/
│   │   └── __init__.py  trainer.py  losses.py  checkpoint.py
│   ├── evaluation/
│   │   └── __init__.py  metrics.py  checkpoint.py  groups.py
│   │       explain.py  diagnostics.py  robustness.py
│   └── llm/  client.py  prompts.py
├── configs/
│   ├── datasets/  amlsim_hi_small.json  amlsim_li_small.json  XploreML.json  PaySim.json
│   ├── models/  account.json
│   ├── experiments/  graph.json  vllm.json
│   └── ablations/  no_groups.json
├── docs/  architecture.md  data_pipeline.md  refactor_report.md
├── scripts/
│   ├── run_phase1.py  run_data_pipeline.py  summarize_data_pipeline.py
│   └── verify_preprocessing_samples.py  fetch_preprocessing_snapshots.py  fetch_preprocessing_sources.ps1
├── tests/
│   ├── test_refactor_entrypoints.py  test_research.py  test_api_key_file.py
│   └── test_causal_features_sampling.py  test_phase1_audit.py  test_preprocess_validation.py
├── legacy/
│   ├── README.pre-refactor.md  account_prototype.py  phase1.py
│   ├── test_account_prototype.py  test_phase1.py
│   ├── config_snapshots/  phase1.json  research_*联调配置  research/原消融配置和命令
│   └── transaction_graph/
│       ├── README.md  train.py  evaluate.py  full_compare.py
│       ├── dataset.py  graph.py  group_builder.py  labels.py
│       ├── multiview.py  group_encoder.py  model.py
│       ├── trainer.py  losses.py  evaluation.py
│       └── tests/  test_data_mvp.py  test_stage1.py  test_stage2.py
└── third_party/  data/  outputs/                       # 原地保留参考、数据和运行产物
```

## 文件迁移

| 原路径 | 新路径及处置 |
|---|---|
| `mugel.research.data`、`mugel.proposal.AccountDataset` | `data/dataset.py`、`account_snapshot.py`、`account_graph.py`。保留正式快照使用的字段，去掉被覆盖的原型计算。原型模型整体保留在 `legacy/account_prototype.py` |
| `data/graph_builder.py` | 索引、持久化资金流数组格式保留在 `data/index.py`。交易图局部边与超边查询迁入 `legacy/transaction_graph/graph.py` |
| `data/dataset.py`、`group_builder.py` | 原交易图文件迁到 `legacy/transaction_graph/` 同名文件。正式 `data/dataset.py` 现为账户接口 |
| `data/labels.py`、`causal.py` | 原始 Pattern 解析留在 `data/labels.py`。专属事件匹配迁入交易图 `labels.py`。Phase 1 加载归档为 `legacy/phase1.py`，共享拟合函数进入 `data/features.py` |
| `research/model.py` | `models/model.py` 的 `MuGELAML` 统筹 `encoder.py`、`group.py` 和 `fusion.py`；保留原权重键 |
| `research/semantic.py` | `models/semantic.py` 负责边界与证据。`llm/client.py`、`prompts.py` 管理 HTTP、缓存和模板 |
| `research/runner.py` | `training/trainer.py` 执行正式训练，`training/checkpoint.py` 共享恢复工具。旧转发入口已清理 |
| `evaluation.py`、`research/{explain,diagnostics,robustness}.py` | `evaluation/`；交易图 `stage2_metrics` 归档到它自己的 `evaluation.py`。新增冻结评价及独立候选诊断 |
| 原 `models/{model,multiview,group_encoder}.py`、`training/{trainer,losses}.py` | 交易图专属逻辑进入 `legacy/transaction_graph/`。共有二分类损失留在正式 `training/losses.py` |
| 根目录历史脚本和 Phase 1 | `train.py`、`evaluate.py`、`full_compare.py` 的实现进交易图归档，根目录的重复转发入口已清理。`scripts/run_phase1.py` 和跨实验线验证脚本保留历史复现能力 |
| `research/experiments.py`、旧配置 | `mugel/experiments.py` 使用显式基配置生成实验，`configs/` 采用数据、模型、实验和消融分层。旧配置原样归档 |
| 原 README 与测试 | 原 README 归档；正式 README 重写。交易图专属测试随实现迁移，原型和 Phase 1 测试单独归档，新增配置/组批/训练恢复测试 |

保留现有预处理字段、时序分区、因果工程特征侧车、训练采样及其持久化格式。没有重新处理四套全量原表。正式账户数据加载无需读取交易节点的持久化资金流数组。模型依赖、数据流和配置细节见 [账户图架构](architecture.md)。可复现命令见 [README](../README.md)。

## 实际验证

恢复点版本共 47 项测试通过。四数据集在相同种子和原有训练协议下，以每分区 128 个目标完成 1 轮图训练和 1 轮 mock LLM 门控训练。每个数据集另外比对 12 个真实目标，包括三段时间边界与正例。图关系、数组特征和掩码、辅助标签、采样序列、初始状态、图分支与语义分支输出、最终样本 ID、保存预测和评价指标均通过前后精确一致性比较。种子特意为开发冒烟选择，以保证三个小分区存在正例。

| 数据集 | 种子 | 固定快照 | 验证选择的门控 | 验证 AP | 测试 AP |
|---|---:|---:|---|---:|---:|
| HI-Small | 16 | 12 | 启用 | 1.00000 | 0.01351 |
| LI-Small | 2772 | 12 | 回退图模型 | 0.02335 | 0.00990 |
| XploreML | 260 | 12 | 启用 | 0.16667 | 0.01538 |
| PaySim | 166 | 12 | 回退图模型 | 0.05882 | 0.25000 |

新版本共 **49 项测试通过**，其中正式入口 20 项、归档交易图 14 项、归档原型与 Phase 1 共 15 项。通过正式 CLI 对四个数据集执行 `validate`、图模型 `train` 和旧账户 checkpoint 的 `evaluate`，冻结重算的测试指标与旧记录一致。`prepare` 另外用小型原始 CSV 验证。原 `stage1_smoke` 和 `stage2_smoke` 的真实历史 checkpoint 都能严格加载进归档模型。静态导入检查确认正式包没有导入归档代码。

以上用于结构回归。没有用 mock 分数作性能或语义有效性结论。账户模型仍为逐目标前向，新增 PyG 批处理供数据验证和后续优化。当前对于无有效评分的语义训练仍报告该阶段无法训练，未静默改变回退策略。旧候选风险与成员模型由归档入口复现，账户正式主线不新增这些预测头。后续优先在固定时间划分比较账户图基线、群组消融与训练采样，使用真实 vLLM 的小预算试验单独检查证据通过率和延迟。
