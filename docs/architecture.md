# MuGEL-AML 账户图研究主线

## 调用链

```text
mugel.cli ── 配置加载、继承、环境解析
   ├─ prepare → data.preprocess → data.index → 标准化数组、时间划分和历史索引
   ├─ validate → data.validation → Dataset → account_snapshot / account_graph → PyG 校验
   ├─ train → training.Trainer → Dataset / TargetSampler → MuGELAML → 验证选模与阈值
   │                              └─ models.semantic → llm.client → vLLM / DeepSeek / 同济平台 / SoleAPI
   └─ evaluate → evaluation.checkpoint → 固定 checkpoint、目标行号、语义评分与阈值
```

`src/mugel/` 不导入 `legacy/`。共享层保留原始字段适配、账户历史索引、训练拟合特征、训练采样和交易指标。历史 PyG 交易图、成员分类器和其专用监督保留在 `legacy/transaction_graph/`，它可以单向使用共享层。

## 数据接口

`data.dataset.Dataset.sample(chronological_row)` 返回一个目标的账户快照。`x[N,4]` 为账户行为历史统计，`edge_index[2,E]` 为有向账户边，`edge_attr[E,5]` 和 `edge_categories[E,3]` 为历史交易属性。`temporal[2,It]` 和 `frequency[2,If]` 分别关联账户和对应超边。`endpoints[2]` 索引目标两端账户，`target_x[8]` 和 `categories[3]` 是目标特征。`groups` 是候选边行号列表，`group_features[G,13]` 是结构特征。`account_ids` 和 `evidence_ids` 可追溯到原账户和历史交易行。

可选 `engineered_x[35]` 由特征侧车读取，采样器用其中的行为特征；PaySim 的特征残差配置还将 35 维向量接入预测 logit。基础模型输入宽度保持兼容。扰动重建的样本不复用完整图上的工程特征。`data.collate` 将账户、时间超边、频率超边、历史边和候选分别偏移，供 PyG 组批和下游使用。Trainer 保留逐目标前向与梯度累积，避免改变数值顺序和原有协议。候选辅助标签通过 `group_targets` 单独计算，严格只给训练段符合条件的 Pattern 共同归属或全正常候选监督。

| 模块 | 入口与输入 | 输出 |
|---|---|---|
| 多视图 | `models.encoder.encode`，账户快照 | 账户嵌入、边属性、目标嵌入、视图权重 |
| 群组增强 | `models.group.enhance`，原候选及目标嵌入 | 上下文、注意力、Pattern 凝聚辅助 logits 和候选编号 |
| 语义反馈 | `models.semantic`，基于验证阈值筛边界，组织并核验因果证据；`llm.client` 负责认证、HTTP、缓存和预算 | 核验通过的 `[0,1]` 评分或 `None`。请求重试策略与旧版一致，失败请求仍占预算 |
| 门控 | `models.fusion.fuse`，目标、群组上下文及可选评分 | 初始 logit、最终 logit、有界残差。禁用语义或缺少有效分数时走原图输出 |

`MuGELAML` 保持历史参数名、初始化顺序和数学定义。阶段一选验证 AP 最佳的图主干。语义阶段冻结主干，验证集选择门控与阈值，测试分区只在选择完成后参与最终评价。`group_diagnostic_count` 可在独立评价时附加候选风险标签分布与 Pattern/Alert 参考覆盖；真实成员分类和候选风险分类的历史指标由 legacy 独立评价。现版账户模型的辅助头预测 Pattern 凝聚性，不能用作另一套候选风险或成员 logits。

## 产物、恢复和配置

正式配置分为 `configs/datasets`、`models`、`experiments` 与 `ablations`。`extends` 相对其 JSON 文件，数据和输出路径相对当前工作目录；可用 `${VARIABLE}` 注入环境值。训练保存配置、种子、数据指纹、源码哈希、Git 提交、目标 ID、日志、指标、预测和 checkpoint。运行目录推荐 `outputs/experiments/<dataset>/<experiment>/<seed>`，历史目录不参与默认汇总。

`progress.log` 和标准输出同步记录阶段、完成笔数、百分比、速度和阶段剩余时间估计。默认每 1,000 笔或 60 秒更新一次，可用 `log_every` 和 `progress_interval_seconds` 调整。`semantic_rank_train` 是冻结图模型在训练集上重打分，`semantic_requests` 单列请求进度、核验状态与缓存命中。`train.log` 和 `history.json` 保留原有 epoch 指标格式。

`save_resume: true` 记录 `last_graph.pt`，支持用新 `run_dir` 从图训练 epoch 边界恢复优化器、可选 StepLR 及随机状态，之后从最佳图主干重新运行后续语义阶段。`scheduler` 和 `early_stopping_patience` 仅显式启用；原配置训练预算和验证选择不变。当前支持评估阶段恢复和图阶段续训，语义阶段中途恢复尚未实现。

旧账户 `best.pt` 保持原键名，可以使用统一 `evaluate`。有采样时保留同目录 `sample_ids.npz`，选中门控时还须保留 `semantic_records.json`，评估重放已核验评分且不重新调用 API。裸 `stage1.pt` 只包含主干权重，不能独立提供原实验的阈值和样本。旧交易模型 `best.pt` 通过 `python -m legacy.transaction_graph.evaluate` 读取。

已知实验边界：超边与候选仍按目标构图。正式全量的耗时需单独评估。训练集没有任何通过核验的评分时，沿用历史行为将门控实验标为无法训练。真实 vLLM 服务的吞吐和分数质量需要独立运行验证。
