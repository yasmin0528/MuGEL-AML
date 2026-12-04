# MuGEL-AML

## 1. 项目说明

MuGEL-AML（Multi-view Group-Enhanced Learning for Anti-Money Laundering）围绕交易异常二分类，结合资金流、时序、频率多视图关系、候选团体表示与大模型语义评分开展反洗钱研究。

项目包含三组入口：

| 入口 | 功能 | 核心实现 |
|---|---|---|
| Phase 1 数据管线 | 四套数据预处理、质量审计、严格历史采样、三视图及 PyG 批处理 | `data/preprocess.py`、`data/audit.py`、`data/causal.py` |
| 账户图研究流程 | 多视图账户编码、候选链/环/扇入/扇出、金额遮蔽重建、语义门控与扰动解释 | `research/` |
| 交易节点模型 | 多视图交易编码、群组增强、训练与评估 | `data/dataset.py`、`models/`、`training/` |

Phase 1 使用账户实体和有向多重交易边。同一对账户的多次交易分别保留，历史满足 `timestamp < as_of`。默认最多 16 个账户、64 笔历史交易，邻域深度最多 3。窗口配置位于 `configs/phase1.json`：HI/LI 为 24 小时，XPloreML 为 7 步，PaySim 为 24 步。

PyG 数据以交易表 `x[N,4]`、账户表 `account_id[A]` 组织。`accounts/flow_edge_index[2,N]` 指向账户表；时序和频率超边索引指向交易表及各自超边表。`id` 保存来源交易编号，`chronological_id` 保存时间排序行号。`inputs()` 提供输入特征，`sample()` 附加目标标签，`supervision()` 提供 Pattern/告警集合元数据。

账户图研究流程将交易表示与候选结构表示融合生成初始风险分数，再对边界样本调用语义服务。通过核验的语义分数进入有界门控。解释流程按配置选取目标，执行视图、候选增强和历史交易扰动。

四数据集的因果特征、训练目标难度采样、运行命令和统计口径见 [数据处理说明](docs/data_pipeline.md)。

### 1.1 HI-Small 群组增强配对实验

交易节点模型的小规模实验，seed=42。基础模型和群组增强模型在同一组 2,048 笔测试交易上评估，其中包含补充采样的 32 笔正例，正例比例为 1.5625%。各模型的分类阈值由验证集确定；群组增强版本从基础模型初始化后继续训练。

| 指标 | 基础模型 | 群组增强模型 |
|---|---:|---:|---:|
| F1 | 22.22% | 34.88% |
| AP | 0.1480 | 0.2225 |
| ROC-AUC | 0.8744 | 0.9241 |
| Precision | 22.58% | 27.78% |
| Recall | 21.88% | 46.88% |

这组配对实验中，群组增强版本的召回率与 F1 均提高。结果对应“增加群组增强并继续训练”的组合设置，下一步采用统一训练预算、完整时间划分和多个随机种子进行模块消融。

实验材料：[指标](outputs/stage2_smoke/metrics.json)、[配置](outputs/stage2_smoke/config.json)、[测试样本索引](outputs/stage2_smoke/sample_ids.npz)。

### 1.2 数据与因果构图进展

| 项目 | 已完成结果 |
|---|---|
| 全量数据审计 | 四套数据共 19,357,439 笔交易，完成原始 CSV 与处理数组的一致性检查 |
| 数据自动化测试 | 25 项通过，覆盖时间划分、历史窗口、未来扰动、监督隔离、采样限制及 PyG 批处理 |
| 真实构图检查 | 四套数据的 train/val/test 各选 6 个目标，共 72 个目标通过构图与批处理检查 |
| 资金流、时序、频率视图 | 统一交易 ID 与账户 ID，按目标时间构建历史上下文 |
| AMLworld HI-Small 群组元数据 | 370 个 Pattern，匹配 3,209 笔交易 |
| AMLworld LI-Small 群组元数据 | 117 个 Pattern，匹配 1,023 笔交易 |
| XPloreML 告警元数据 | 388 个告警集合，覆盖 1,282 笔正例 |

实验材料：[审计与构图结果](outputs/phase1/all_results.json)、[阶段报告](outputs/phase1/phase1_report.md)、[最近一次数据回归测试](outputs/cleanup_tests_20261201.log)。四套数据的完整规模与正例比例见第 3 节。

### 1.3 DeepSeek 语义分支联调

账户图研究流程在 HI-Small 上完成一次真实 API 开发实验，seed=42，训练、验证、测试各 2,048 笔交易；验证集含 4 笔正例，测试集含 8 笔正例。

| 项目 | 结果 |
|---|---:|
| API 请求数 | 16 |
| 通过当前证据核验的响应数 | 8 |
| Token 总量 | 62,087 |
| API 调用累计耗时 | 265.84 秒 |
| 整次运行耗时 | 839.08 秒 |
| 最终测试 F1 | 2.27% |
| 最终测试 AP | 0.0313 |
| 最终测试 ROC-AUC | 0.7329 |
| 验证集模型选择 | 保留图模型，gate_selected=false |

已接通证据打包、语义评分、交易引用与路径核验、门控训练和验证集选择。本轮语义融合未改善验证 AP，最终采用图模型预测。下一步围绕证据组织、有效响应比例和语义融合开展配对实验。

实验材料：[联调指标](outputs/research_deepseek_e2e_20261119/metrics.json)、[实验配置](outputs/research_deepseek_e2e_20261119/config.json)。该实验使用账户图模型及独立抽样，与 1.1 节分别展示。

### 1.4 相关仓库的历史实验

| 仓库与实验 | 数据集 | Test F1 | Test AP | 运行记录 |
|---|---|---:|---:|---|
| antifraud：RGTAN full，seed=2023 | XPloreML | 33.33% | 0.2105 | 指标已写入；元数据收尾发生 data_fingerprint 未定义错误 |
| refactored：类脑模型 baseline，seed=42 | AMLdataset / XPloreML | 1.12% | 0.00512 | 历史消融 baseline 结果 |

这两条开发线分别使用各自的模型与评测协议。指标来源：[antifraud](../antifraud/results/xploreml/full/seed_2023/rgtan_xploreml_full_seed2023_20260815_013930/final_metrics.csv)、[refactored](../refactored/outputs/ablation/6.9output/baseline/run_20260609_023052/results/results.csv)。

## 2. 项目结构

```text
MuGEL-AML/
├── README.md                       # 统一项目说明
├── requirements.txt                # Python 依赖
├── train.py                        # 交易节点模型训练入口
├── evaluate.py                     # 检查点评估入口
├── full_compare.py                 # HI-Small 对比实验入口
├── configs/
│   ├── phase1.json                 # 数据路径与因果采样配置
│   ├── research_smoke.json          # 账户图开发配置
│   ├── research_deepseek_e2e.json    # DeepSeek 联调配置
│   ├── deepseek.local.json          # 本地 API 密钥配置
│   └── research/                   # 主实验、消融与敏感性配置
├── data/
│   ├── AMLSIM/                     # AMLworld 原始 CSV 与 Patterns
│   ├── XPloreML/                   # AMLdataset.csv 等竞赛文件
│   └── archive/                    # PaySim.csv
├── src/mugel/
│   ├── data/                       # 预处理、审计、历史索引、图接口与标签
│   ├── research/                   # 账户图、语义融合、解释与研究运行器
│   ├── models/                     # 交易节点模型
│   ├── training/                   # 损失、训练与检查点评估
│   ├── evaluation.py               # 分类与群组指标
│   └── proposal.py                 # research 复用的账户采样基础实现
├── scripts/                        # 审计、构图验证、源码获取工具
├── tests/                          # 数据、模型、语义和批处理测试
├── third_party/preprocessing/      # 公开预处理参考源码及版本清单
└── outputs/                        # 审计、日志、预测、检查点与历史报告
```

全量处理数据位于 `D:/科研/MuGEL-AML-mvp/<dataset>/`，包含交易特征、标签、时间划分、账户映射及历史索引。`outputs/phase1/` 保存四套数据审计、逐群组统计和构图检查结果；历史阶段报告同目录保存。

`third_party/preprocessing` 中的 IBM Multi-GNN 用于 AMLworld 字段与账户图处理参考，PaySim 仓库用于分块清洗和特征处理参考。各目录的清单记录源码版本与校验值。

## 3. 四个数据集的特征、规模和正例比例

下表统计本地完整研究数据。HI/LI 与 XPloreML 的正例为洗钱标签，PaySim 的正例为欺诈标签。

| 数据集 | 交易数 | 账户数 | 正例数 | 正例比例 |
|---|---:|---:|---:|---:|
| AMLworld HI-Small | 5,078,345 | 515,088 | 5,177 | 0.101943% |
| AMLworld LI-Small | 6,924,049 | 705,907 | 3,565 | 0.051487% |
| XPloreML | 992,425 | 9,999 | 1,282 | 0.129179% |
| PaySim | 6,362,620 | 9,073,900 | 8,213 | 0.129082% |

| 数据集 | 原始特征 | 交易标签 | 集合标签与时间 |
|---|---|---|---|
| AMLworld HI-Small | 发送/接收银行与账号、收付金额、收付币种、支付方式、时间 | `Is Laundering` | `Patterns.txt`；时间转为秒 |
| AMLworld LI-Small | 与 HI-Small 相同 | `Is Laundering` | `Patterns.txt`；时间转为秒 |
| XPloreML | `TX_ID`、发送/接收账户、`TX_TYPE`、`TX_AMOUNT`、`TIMESTAMP` | `IS_FRAUD` | `ALERT_ID` 告警集合；原生时间步 |
| PaySim | `step`、交易类型、金额、发送/接收账户、双方交易前后余额、`isFlaggedFraud` | `isFraud` | 交易级监督；原生时间步 |

统一处理方式：

- AMLworld 账户使用“银行＋账号”联合标识；各数据集将账户映射为整数索引。
- 连续 Core 特征为付款金额 `log1p`、收款金额 `log1p`、自转账标记、币种相等标记。
- 类别特征为交易类型、付款币种、收款币种，按列使用固定 1024 桶编码。当前四套数据各列实际类别均无桶冲突。
- XPloreML 和 PaySim 使用同一交易金额填充收付金额，币种编码为 unknown；相等标记沿用两列相等的定义。
- PaySim 的余额字段和 `isFlaggedFraud` 留在原始数据中，Core 特征使用金额、账户关系与交易类型。
- 按时间近似划分 70% / 15% / 15%，同一时间戳归入同一分区。训练归一化参数由训练分区拟合，Phase 1 默认输出原 Core 特征。
- HI/LI 分别有 370 / 117 个 Pattern，匹配 3,209 / 1,023 笔交易；未匹配正例的群组状态为 unknown。XPloreML 有 388 个告警集合，覆盖 1,282 笔正例。

XPloreML 来源：[XPloreML (GDSC ML Study Jams)](https://www.kaggle.com/competitions/xploreml-gdsc-ml-study-jams/overview)。程序数据集名称为 `amlsim_hi_small`、`amlsim_li_small`、`XploreML`、`PaySim`。

## 4. 运行脚本

以下命令在仓库根目录的 PowerShell 中执行。

```powershell
Set-Location 'E:\反洗钱\MuGEL-AML'
$py = 'D:\科研\mugel-env\Scripts\python.exe'
$env:PYTHONPATH = "$PWD\src"
# 新环境安装依赖
& $py -m pip install -r requirements.txt
```

**四套数据预处理**：输出到一个新的处理目录。

```powershell
foreach ($dataset in @('amlsim_hi_small','amlsim_li_small','XploreML','PaySim')) {
    & $py -m mugel.data.preprocess --dataset $dataset --output-root 'D:\科研\MuGEL-AML-processed' --chunksize 200000
}
```

**数据审计与因果构图**：数据根目录、输出位置和窗口由 `configs/phase1.json` 指定。

```powershell
& $py scripts/run_phase1.py --config configs/phase1.json --mode all
& $py scripts/run_phase1.py --config configs/phase1.json --mode audit
& $py scripts/run_phase1.py --config configs/phase1.json --mode smoke
& $py scripts/verify_preprocessing_samples.py
```

**数据自动化测试**：

```powershell
& $py -m unittest discover -s tests -p 'test_phase1*.py' -v
& $py -m unittest discover -s tests -p test_data_mvp.py -v
& $py -m unittest discover -s tests -p test_preprocess_validation.py -v
```

**账户图研究流程**：运行前设置配置中的 `data_dir`、新的 `run_dir`、`device` 和 `semantic.enabled`。

```powershell
& $py -m mugel.research.runner --config configs/research_smoke.json
& $py -m mugel.research.runner --config configs/research/full_42.json
& $py -m mugel.research.experiments aggregate --root outputs --output outputs/research_summary.json
```

**vLLM 在线语义推理**：在推理环境安装 vLLM，并启动支持 Chat Completions 和 JSON 输出的指令模型。训练进程通过 HTTP 请求评分，仍由数据层和语义核验控制可见证据。

```bash
vllm serve /path/to/model --served-model-name mugel-aml --host 127.0.0.1 --port 8000
```

在 Linux 训练环境中安装 `requirements.txt` 中的训练依赖。将预处理产物放到配置的 `data_dir`，设置新的 `run_dir`，然后运行。如果手头只有原始 HI-Small，可先用下面的预处理命令生成产物：

```bash
PYTHONPATH=src python -m mugel.data.preprocess --dataset amlsim_hi_small --data-root data --output-root data/processed
PYTHONPATH=src python -m mugel.research.runner --config configs/research_vllm_smoke.json
```

该配置是小样本联调。正式训练时将 `limit` 设为 `0`，并按训练资源设置 `device` 和 `epochs`。`semantic.model` 应与服务端 `--served-model-name` 一致。若推理服务设置了密钥，在配置中添加 `"api_key_env": "VLLM_API_KEY"`，并通过环境变量提供密钥。保留的 DeepSeek 配置从 `configs/deepseek.local.json` 读取 `api_key`。`explain_count` 设置解释目标数量，`explanation_semantic_budget` 设置解释重新评分预算。

**交易节点模型训练与评估**：

```powershell
& $py train.py --dataset amlsim_hi_small --stage 1 --smoke --run-dir outputs/stage1_new
& $py train.py --dataset amlsim_hi_small --stage 2 --smoke --init-checkpoint outputs/stage1_new/best.pt --run-dir outputs/stage2_new
& $py evaluate.py --checkpoint outputs/stage1_new/best.pt --split test --full
```

**PyG 数据加载**：

```python
from mugel.data.causal import CausalDataset, SamplerConfig
from torch_geometric.loader import DataLoader

dataset = CausalDataset(
    'D:/科研/MuGEL-AML-mvp/XploreML',
    split='train',
    config=SamplerConfig(7, 7, 7),
)
batch = next(iter(DataLoader(dataset, batch_size=8, num_workers=0)))
dataset.close()
```

**参考源码获取**：

```powershell
& $py scripts/fetch_preprocessing_snapshots.py
& ./scripts/fetch_preprocessing_sources.ps1
```

## 5. 更新日志

| 日期 | 更新内容 |
|---|---|
| 2026-12-01 | 合并项目说明至 README；清理重复文档、空占位目录、缓存和失败克隆目录；阶段报告整理到 outputs/phase1；补充群组增强配对实验、数据构图验证、DeepSeek 联调及相关仓库历史结果。 |
| 2026-11-22 | 完成四套数据全量一致性审计；加入因果采样、三视图与 PyG 批处理接口；25 项数据测试通过，72 个真实目标完成构图检查。 |
| 2026-11-20 | 加强字段、标签和金额校验；加入磁盘分块暂存与输出发布流程；验证四套原始数据抽样转换。 |
| 2026-11-19 | 加入账户图研究运行器、候选结构编码、金额遮蔽重建、语义门控和扰动解释；完成 DeepSeek 小规模接口联调。 |
| 2026-11-13 | 建立四套数据统一预处理、交易节点多视图模型及训练评估入口。 |
