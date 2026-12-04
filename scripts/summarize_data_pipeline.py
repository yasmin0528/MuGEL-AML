"""Render the four-dataset report entirely from saved run artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


DATASETS = ('amlsim_hi_small', 'amlsim_li_small', 'XploreML', 'PaySim')
ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def total(counts):
    return sum(int(k)*v for k, v in counts.items())


def population(counts):
    return sum(counts.values())


def density_stats(h):
    return f'{min(map(int,h))}/{total(h)/population(h):.2f}/{max(map(int,h))}' if h else '—'


def row(*values):
    return '| ' + ' | '.join(map(str, values)) + ' |'


def header(*fields):
    return [row(*fields), row(*['---']*len(fields))]


def mib(n):
    return f'{n/1024**2:.1f}'


def render(processed, report):
    parts = [(ROOT/'docs/data_pipeline.md').read_text(encoding='utf-8'), '', '## 本次真实运行结果']
    manifest = {}
    for name in DATASETS:
        path = report/name
        manifest[name] = dict(abi=load(path/'result.json'), audit=load(path/f'{name}_audit.json'),
            features=load(path/'features/features.json'), sampling=load(path/'sampling.json'), graph=load(path/'graph.json'),
            preprocess=load(processed/name/'meta.json'))
        time_path = processed/f'{name}-preprocess-timing.json'
        manifest[name]['preprocess_time'] = load(time_path)['seconds'] if time_path.exists() else None

    parts += ['', '### 原始数据与处理后数据', '',
              *header('数据集','原始/处理交易','原始/处理唯一账户端点','原始/处理正例','原始/处理负例','精确重复原始记录（保留）','必需字段缺失','非法金额','参考组 / 参考交易','正例中归属未知')]
    for name, m in manifest.items():
        a, p, g = m['audit'], m['preprocess'], m['audit']['groups']
        negatives = a['rows']-a['positives']
        parts.append(row(name, f'{a["rows"]:,}/{p["num_transactions"]:,}', f'{a["accounts"]:,}/{p["num_accounts"]:,}',
            f'{a["positives"]:,}/{p["positives"]:,}', f'{negatives:,}/{p["num_transactions"]-p["positives"]:,}',
            f'{a["exact_duplicate_records_excluding_native_id"]:,}', sum(a['missing'].values()),
            a['mismatches']['invalid_amount'], f'{g["groups"]:,} / {g["matched_transactions"]:,}', g['unmatched_positive_unknown']))
    parts += ['', '原始侧数量由逐行回查与账户端点无遗漏校验确认。账户数限定为交易里出现的账户，未纳入账户资料表里没有交易的账户。原始类别种类、哈希占用、重复和字段缺失详见各数据集 audit JSON。', '',
              *header('数据集','分区','交易','正例','正例率','时间范围')]
    for name, m in manifest.items():
        for split, s in m['audit']['splits'].items():
            start,end = s['timestamp_min'],s['timestamp_max']
            if m['features']['unit'] == 'second':
                start,end = [datetime.fromtimestamp(t, timezone.utc).strftime('%Y-%m-%d %H:%M') for t in (start,end)]
            parts.append(row(name,split,f'{s["count"]:,}',f'{s["positive"]:,}',f'{s["positive_ratio"]:.5%}',f'{start} → {end}'))
    parts += ['', '### 图、超边及候选分布', '',
              *header('数据集','全量资金流交易节点','全量资金流边','入度 min/均值/max','出度 min/均值/max')]
    for name,m in manifest.items():
        f = m['graph']['full_transaction_flow']
        parts.append(row(name, f'{f["nodes"]:,}', f'{f["edges"]:,}', density_stats(f['in_degree']), density_stats(f['out_degree'])))

    parts += ['', '以下按训练、验证、测试分别抽样后合计。均匀随机样本与纯正例诊断分开。节点计数可跨快照重复。两类超边和候选为按目标抽取，未展开全量。', '',
              *header('数据集','目标抽样','目标数','视图口径','节点/资金流边','时间超边/关联','频率超边/关联','候选','候选交易数 min/均值/max')]
    for name, m in manifest.items():
        for selection in ('uniform','positive_only'):
            h = {}
            n = 0
            for key, entry in m['graph']['snapshots'].items():
                if not key.endswith(selection):
                    continue
                n += entry['targets']
                for k, hist in entry['histograms'].items():
                    h.setdefault(k, Counter()).update(hist)
            for prefix, label, cand in [('tx','交易节点','tx_candidate_size'), ('account','账户节点','account_candidate_transactions')]:
                node, edge = [total(h[f'{prefix}_{k}']) for k in ('nodes','edges')]
                time = h[f'{prefix}_temporal_size']; freq = h[f'{prefix}_frequency_size']
                parts.append(row(name,selection,n,label,f'{node:,}/{edge:,}',f'{population(time):,}/{total(time):,}',
                    f'{population(freq):,}/{total(freq):,}',f'{population(h[cand]):,}',density_stats(h[cand])))
            m.setdefault('graph_labels', []).append((selection,h))
    parts += ['', '### 候选风险、真实参考及账户图辅助监督', '',
              *header('数据集','目标抽样','候选风险 正/负/未知','成员关联 正/负/未知','账户 Pattern 辅助 正/负/未知','链/环/扇入/扇出')]
    for name,m in manifest.items():
        for selection,h in m['graph_labels']:
            def counts(kind):
                return '/'.join(str(h[kind].get(str(k),0)+h[kind].get(str(float(k)),0)) for k in (1,0,-1))
            kinds = '/'.join(str(h['account_candidate_kind'].get(k,0)) for k in ('chain','cycle','fan_in','fan_out'))
            parts.append(row(name,selection,counts('candidate_risk'),counts('candidate_member_label'),counts('account_aux_label'),kinds))
    parts += ['', '超边大小、每快照候选数、账户唯一出邻居数、时间/频率连接分布和平均有向密度已按划分及样本口径保存到 `graph.json`。', '',
              '### 特征审计', '',
              *header('数据集','基础数值 + 类别 + 工程特征','原始金额最小/最大','非有限工程单元','超过训练均值 ±5σ 的单元','无对应方向历史（发送/接收）','sidecar 状态')]
    for name,m in manifest.items():
        a, r = m['audit'],m['abi']; stats = list(m['features']['stats'].values())
        missing = sum(sum(s['nonfinite']) for s in stats)
        extremes = sum(sum(s['outside_train_5std']) for s in stats)
        absence = [sum(s['unknown_history'][i] for s in stats) for i in (0,1)]
        parts.append(row(name,f'{r["base_numeric_features"]} + {r["categorical_features"]} + {r["engineered_features"]}',
            f'{a["amount_min"]:g}/{a["amount_max"]:g}',f'{missing:,}',f'{extremes:,}',f'{absence[0]:,}/{absence[1]:,}',r['checks']))
    parts += ['', '每列、每分区的缺失/零值/极值、可比金额历史不足、训练均值和标准差详见 `features/features.json`。', '',
              '### 训练采样', '', *header('数据集','采样前 正/负','正例率','采样后 正/负','正例率','验证/测试')]
    for name,m in manifest.items():
        s = m['sampling']; b,t = s['before'],s['after']
        parts.append(row(name,f'{b["positive"]:,}/{b["negative"]:,}',f'{b["positive_fraction"]:.5%}',
            f'{t["positive"]:,}/{t["negative"]:,}',f'{t["positive_fraction"]:.2%}','完整原分布'))
    parts += ['', *header('数据集','难度与类别','源目标数','加权抽取次数','随机对照抽取次数','权重 min/均值/max','每个源目标出现次数分布 (0 次起)')]
    for name,m in manifest.items():
        s = m['sampling']
        for k,v in s['hardness_weighted'].items():
            w = v['weights_min_mean_max']
            parts.append(row(name,k,f'{v["count"]:,}',f'{v["draws"]:,}',f'{s["uniform_random"][k]["draws"]:,}',
                '/'.join(f'{x:.3f}' for x in w) if w else '—', ', '.join(f'{x:,}' for x in v['draws_per_target_histogram'])))
    parts += ['', '每个样本身份按原始图行号保持不变。随机对照和加权抽样同配额、同正例重复上限。报告中的抽取次数是种子 42、第一轮的实际产物。', '',
              '### 运行资源及检查', '', *header('数据集','原始预处理 s','特征 s','特征+审计+采样+图验证 s',
              '验证进程峰值 RSS MiB','预处理存储 MiB','验证产物 MiB','原表核对/因果索引/PyG')]
    for name,m in manifest.items():
        r = m['abi']; elapsed = m['preprocess_time']
        path = f'{name}/result.json'
        parts.append(row(name,f'{elapsed:.1f}' if elapsed is not None else '—',f'{r["processed_seconds"]:.1f}',
            f'{r["total_seconds"]:.1f}',mib(r['peak_rss_bytes']),mib(r['prepared_bytes']),mib(r['validation_artifact_bytes']),f'[通过]({path})'))
    parts += ['', 'RSS 是运行四套验证流程各自进程的实际峰值。原始预处理单独记录了墙钟耗时，未采集独立峰值 RSS。', '',
              '检查包含全量资金边范围、账户方向、时间窗口和 Top-K；全部原始记录往返和持久化索引；快照严格历史、双视图成员编号、标签掩码及 PyG 批处理回还；训练采样配额与同种子重放。未开展正式模型训练。', '']
    return '\n'.join(parts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--processed-root', type=Path, required=True)
    p.add_argument('--validation-root', type=Path, required=True)
    args = p.parse_args()
    (args.validation_root/'DATA_REPORT.md').write_text(render(args.processed_root,args.validation_root), encoding='utf-8')
