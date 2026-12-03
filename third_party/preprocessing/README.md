# 公开预处理代码参考集

本目录保存上游原始代码，供后续适配，不自动执行数据转换、训练或数据库导入。

2026-11-20 状态：IBM/Multi-GNN 已有 ibm_manifest.json；PaySim fraud-detection 的 21 个选定文件已完成并有 SOURCE.json。PaySim ETL 仍为部分下载（已含 scripts/preprocess.py，尚无完整 SOURCE.json），AMLSim Lab 快照尚未完成。以下表格包含计划入口，只有带完整版本清单的目录可视为已完成的源码快照。下载网络持续停滞后已停止本轮续传，保留部分文件；下载脚本支持按 Git blob 校验并复用已有文件。

| 目录 | 来源与用途 | 重点入口 |
|---|---|---|
| ibm-multi-gnn | IBM/Multi-GNN；匹配 AMLworld HI/LI 的账户图边分类数据 | format_kaggle_files.py、data_loading.py、data_util.py |
| paysim-fraud-detection-src | rayenlatrech/fraud-detection-paysim；PaySim 表格特征与时间评测参考 | src/data/make_dataset.py、src/data/clean_dataset.py、src/features/build_features.py |
| paysim-etl-src | ShenggKai/paysim；PaySim 分块读取、账户与交易表提取 | scripts/preprocess.py、scripts/utils.py、scripts/validate_outputs.py |
| amlsim-python-lab-src | TigerGraph-DevLabs/AMLSim_Python_Lab；AMLSim 字段与数据库构图参考 | notebooks/TigerGraph_AMLSim_Demo.ipynb、db_scripts/load、db_scripts/schema |

`*-src` 是从固定提交获取并校验 Git blob SHA-1 的源码快照；各目录的 SOURCE.json 记录提交和 SHA-256。
IBM 目录保留浅克隆 Git 信息。版本清单见 snapshots_manifest.json 和 ibm_manifest.json。
未下载原始数据集、训练权重或数据库镜像。失败克隆产生的空工作区已清理。

## 后续微调范围

1. IBM：银行与账号采用无歧义联合键；归一化只拟合训练集，不能照搬 data_loading.py 对各分区分别调用 z_norm 的方式；在分区级图之上补逐目标的严格时间可见性。
2. PaySim 表格流程：保留 nameOrig/nameDest 供构图；审视其余额字段删除选择；明确预测时间点，再决定哪些余额字段可用。
3. PaySim ETL：复用分块读取和账户映射；不把标签派生 anomaly_flags 或全数据分位数规则作为训练特征；不使用其合成 RBAC/审计数据。
4. XPloreML：竞赛为 https://www.kaggle.com/competitions/xploreml-gdsc-ml-study-jams 。AMLSim Lab 只是相近字段参考，不是该竞赛官方代码；不能直接宣称同一生成版本。
5. 上游代码保留原样，微调另建适配层并记录差异。许可证以各上游仓库随附文件为准；未见许可证时不推断已授予许可。

拉取工具：scripts/fetch_preprocessing_sources.ps1（稀疏 Git），scripts/fetch_preprocessing_snapshots.py（固定提交文件快照）。
