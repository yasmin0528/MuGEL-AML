# MuGEL-AML 四数据集处理与采样

## 原始数据与监督

`mugel.data.preprocess` 严格检查必需字段、有限非负金额、整数时间步、二值标签及交易 ID。按时间稳定排序，用 70%/15%/15% 目标比例切分，同时间戳整体落入同一分区。保留并审计完全相同的记录，因为没有业务证据表明它们是应删除的重复入账。审计从原表逐块回查全部 ID、端点、金额、时间、类别、标签和参考归属，检查索引置换与时间约束。

| 数据集 | 字段与处理 | 参考监督 |
|---|---|---|
| AMLworld HI-Small / LI-Small | 银行与账号联合键，付款/收款金额和币种分开保留，支付方式类别编码。按原始年月日时分解析为整数秒，不推断时区。 | `Is Laundering` 作为交易监督。对 `Patterns.txt` 的时间、双端银行和账户、双金额、币种、支付方式进行完整键匹配。无归属的正例不计入成员负例。 |
| XploreML | 使用有标签的 `AMLdataset.csv`，保留 `TX_ID`、双端账号、交易类型和原生整数步。竞赛 `test_data.csv` 缺少 `IS_FRAUD`，不纳入内部时间划分。 | `IS_FRAUD` 是交易标签。`ALERT_ID` 保留为告警共属参考，允许旧交易节点的 Alert 恢复口径。账户主线关闭将告警共属解释为真实团体的辅助损失。 |
| PaySim | `nameOrig` / `nameDest`、`step`、`type`、`amount`。使用原生 step。 | 采用 `isFraud`，无真实团体成员监督。事后余额、`isFlaggedFraud` 均排除。 |

## 构图与候选

任一目标可见其自身字段，以及时间严格更早的交易。标签、Pattern 和 Alert 与图输入隔离。报告区分两套现有口径。

- **交易节点 PyG 接口** `legacy.transaction_graph.dataset.TransactionDataset`：持久化有向资金流边。前笔收款账户等于后笔付款账户，后笔必须严格晚于前笔，且在长窗内；每前笔保留最近的 16 个后继。同一目标的时间超边以账户、方向和固定时间桶为键，至少 2 笔可见交易；频率超边以有向账户对和固定时间桶为键，至少 3 笔。默认 AML 长窗 24h、时间桶 1h、频率桶 24h；XploreML、PaySim 为 24/1/24 个原生 step。DFS 最大深度 3、每目标最多 6 候选、每账户方向最近 16 条访问信息、每候选最多 64 笔。候选风险是「含已知交易正例」，与 Pattern/Alert 主事件成员归属分开计数和监督。事件匹配按完整因果参考成员集合选唯一最佳 Jaccard，平局或未知归属保持掩码。
- **开题报告账户节点接口** `mugel.data.dataset.Dataset`：局部有向多重账户图。时间超边从严格历史的滑动窗口收集参与账户；频率超边将历史参与频次落在同一 `floor(log2(次数))` 桶的账户相连，同样使用原始交易来源。验证配置邻域交易预算 64、深度 3、最多 8 候选，单超边或候选账户最多 32 个。DFS 输出链、环、扇入、扇出，路径受严格递增时间与交易方向约束。AML 训练段内可确认共同 Pattern 的候选标为 1，全为已知正常交易的候选标为 0，其他候选关闭共同事件损失。
- 时间、频率及候选用因果索引按目标动态提取；样本之间上下文允许重复。报告中的抽样超边、连接和候选数量只统计给定目标集合，不能当成全图去重总数。原生 step 无法衡量小时。时间桶为 1 step、同 step 隔离时，目标自身的桶可能没有超边；历史桶内的多笔交易仍可为历史候选形成超边。

## 特征工程

原有数值输入为 `log1p(付款金额)`、`log1p(收款金额)`、自转账和币种字段相等位；离散输入为支付类型、支付币种、收款币种的固定哈希类别，作为索引而非连续量。原生时间保留；账户主线在真实秒时间下已有日内正余弦特征。没有币种的两个数据集保留 `unknown` 类，原有币种相等位和双金额存在常量或重复，用于保持历史模型接口。新特征不重复上述基础维度。

`features.npy` 保存按时间行号对齐的 35 个 `float32` 特征。PaySim 正式侧车包含原 21 个账户和账户对特征、TRANSFER/CASH_OUT 历史计数、4/24/72 step 金额总量、72 step 活动量及同类型金额分位和偏离。其他数据集沿用已有布局。每个历史窗口使用 `[t−w,t)`；同类型金额参考分布、归一化均值和标准差只在训练分区拟合。读取时标准化并截在 `[-8,8]`，近常量列标准差置 1。

| 列名 | 计算与业务用途 | 适用范围 |
|---|---|---|
| `{sender,receiver}_count` | 发送者历史付款、收款者历史收款的 `log1p(次数)`。分别刻画方向多重度和活动基线。 | 全部 |
| `{sender,receiver}_short_count` | 同方向短窗 `log1p(次数)`。与长窗共同反映短时爆发。 | 全部 |
| `{sender,receiver}_opposite_count` | 发送者收款、收款者付款的长窗 `log1p(次数)`。区分中转账户与单向账户。 | 全部 |
| `{sender,receiver}_gap` | `log1p(目标时点−最近同方向历史时点)`，无历史为 0，由次数区分不可得与有效时间间隔。 | 全部 |
| `{sender,receiver}_amount_mean` | 长窗同方向可比 `log1p(金额)` 的均值。无可比历史时为 0。 | AML 按各端相同已知币种；其他数据按单一金额字段 |
| `{sender,receiver}_amount_std` | 同一集合的总体标准差，少于 2 条记 0。 | 同上 |
| `{sender,receiver}_amount_deviation` | 当前对数金额减历史均值，再除以 `max(历史标准差,0.25)` 并截至 `[-8,8]`，少于 2 条记 0。识别金额突变。 | 同上 |
| `{sender,receiver}_amount_support` | 可比历史笔数的 `log1p`，用于识别上述统计缺失或稀疏。 | 同上 |
| `pair_count`, `reverse_pair_count` | 长窗内同向与反向账户对笔数的 `log1p`。刻画频繁重复和资金回流。 | 全部 |
| `pair_share` | 同向账户对次数 / `max(发送方历史付款笔数,1)`，刻画资金集中度。 | 全部 |
| `{sender,receiver}_recent_neighbors` | 长窗内每端同方向最近最多 8 笔的对手账户去重数取 `log1p`，衡量局部多样性。相同历史时点依源稳定顺序截断。 | 全部 |
| `{sender,receiver}_amount_sum_short/long` | 短窗和长窗内同方向金额总量取 `log1p`，补充单笔金额偏离与活动次数。 | PaySim |
| `{sender,receiver}_{transfer,cash_out}_count_24` | 严格历史内对应交易类型的发送/接收笔数取 `log1p`。非 PaySim 数据集为零。 | PaySim |
| `{sender,receiver}_count_72`, `{sender,receiver}_amount_sum_72` | 同方向 72 step 历史次数和累计金额取 `log1p`。 | PaySim 正式实验 |
| `type_amount_percentile`, `type_amount_iqr_deviation` | 当前对数金额在同类型训练分布中的经验分位数及相对中位数的四分位距偏离。 | PaySim 正式实验 |

账户快照审计还计算实际唯一出邻居数和有向局部密度 `非自环唯一有向边/(N*(N−1))`，它们是有预算的快照统计。不同币种的金额不直接求和或比较。没有历史用支持度显式表达；“无历史”不等同于缺失原始字段。侧车通过 prepared 元数据摘要、特征 schema 版本和形状检查绑定，必须与同一次处理产物一同复用。PyG 以 `engineered_x[N,35]` 批处理，账户样本以 `engineered_x[35]` 提供目标向量。模型基础输入维度不变；启用特征残差的模型从 21 维增至 35 维，因此旧特征侧车及特征残差 checkpoint 需要重建或重训。

## 训练目标采样

实现分层限额的加权采样。SMOTE 对连续表格特征可插值，但没有真实的时间、账户与边，无法构造可信的图上下文，所以未合成节点。随机正例过采样与随机负例下采样作为同配额对照。普通 `WeightedRandomSampler` 可改变期望比例，但无法保证每轮配额及单个样本重复上限，因此采用分层加权抽取。

表示向量由当前对数付款额、两端长短窗次数、两端金额偏离和账户对重复数构成。以训练标准化参数限制极值，计算到训练正常和正例均值向量的 RMS 距离 `d0,d1`。孤立性 `I=exp(−0.5*(发送长窗log次数+接收长窗log次数))`。正例稀有度 `R=1−sqrt(训练模式频数/最大模式频数)`。AML 已归属样本用 Pattern **类型**，多重归属取最大稀有值；未知归属、XploreML、PaySim 用交易类型代理。负例将交易类型、标准化金额区间和端点活动区间组合成训练桶，定义非冗余度 `U=1/sqrt(桶内训练负例数)`。

```text
正例原始难度 = 0.30 I + 0.50 exp(−d0) + 0.20 R
负例原始难度 = 0.55 d0/(d0+d1+1e−8) + 0.30(1−exp(−d0))
             + 0.15 U(1−I exp(−d0))
校准难度 h = clip((原始难度 − 类内训练 Q05)/(类内训练 Q95 − Q05), 0, 1)
类内权重 w = clip(1 + strength*(2h − 1), min_weight, max_weight)
```

类内 Q80 及以上作为默认难样本报告分界，有同分时比例可超过 20%，退化分布用中性权重。距离只是静态启发式，属于难样本并不代表模型会错分。正例不足时每笔最多 4 张抽样票，负例不放回。默认 5% 正例，每轮目标数约为训练正例数的 40 倍（约 2 倍正例出现次数），受负例池和重复上限约束。`epoch_size` 可显式控制预算。分层配额先控制类别占比，`w` 再控制各类内难度，避免同时叠加强正例 BCE 权重。采样配置可调比例、预算、系数、上下限、分界和种子。`draw(epoch, model_hardness, blend)` 接受与训练 ID 对齐的置信度难度，当前仅用静态分数。

训练重采样不删除任何历史交易、不改变标签或时间切分。启用账户研究入口的 `sampling` 时需要 `limit=0`，全验证和全测试保持原始分布。各轮实际目标 ID 单独保存。采样器和常规模型输入互相隔离。

## 入口与产物

账户主线优先使用 `mugel.cli prepare/validate`，见 [README](../README.md)。以下保留原四数据集报告的跨实验线验证命令。

```bash
export PYTHONPATH=src
python -m mugel.data.preprocess --dataset XploreML --data-root data/raw --output-root data/processed
python scripts/run_data_pipeline.py --dataset XploreML --raw-root data/raw --processed-root data/processed --output-root outputs/data_validation
```

按需替换 `--dataset` 为 `amlsim_hi_small`、`amlsim_li_small` 或 `PaySim`。`--data-root` 与 `--raw-root` 都指向包含 `AMLSIM/`、`XPloreML/`、`archive/` 的上一级。可用 `--sampling-config` 传入 `SamplingConfig` 的 JSON 覆盖项，`--sampling-only` 基于现有侧车重算采样产物。跑对照时保留不同配置的输出副本。

- `src/mugel/data/features.py`：逐交易因果特征、训练拟合和侧车接口。
- `src/mugel/data/sampling.py`：难度评分、分层加权抽样和动态难度接口。
- `scripts/run_data_pipeline.py`：全量原始记录核查、特征和采样构建、稀疏图验证及结果写出。
- `scripts/summarize_data_pipeline.py`：从四套验证结果和预处理元数据重建汇总报告。
- `src/mugel/data/dataset.py` 和 `legacy/transaction_graph/dataset.py`：可选工程特征和现有图结构一起交付，保持原输入维度。
- `legacy/transaction_graph/group_builder.py`、`legacy/account_prototype.py` 和账户研究数据集：DFS 完成后释放递归闭包，避免 Windows 持有已结束实验的内存映射。
- `src/mugel/training/trainer.py`：正式训练入口在配置中设置 `data.feature_dir` 和 `sampling: {"positive_fraction": 0.05, "seed": 42}`。旧训练策略只需保留原配置。
- `tests/test_causal_features_sampling.py` 和 `tests/test_research.py`：时间边界、共时隔离、币种可比性、追加未来、重采样配额、标签隔离及研究入口接线。
