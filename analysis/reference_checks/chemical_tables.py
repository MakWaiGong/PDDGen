"""T1 development references: check local source cells and render separate non-ranking tables."""
import argparse
import csv
from pathlib import Path

from pddgen.evaluation.validation import check
from pddgen.data.artifacts import file_hash
from . import scperturbench as wei

TASK = Path(__file__).resolve().parents[2] / 'benchmarks/tasks/perturbation_prediction'
TARGET = TASK / 'leaderboards/SOTA.md'


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(headers, values):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|---|' + '---:|' * (len(headers) - 1),
                      *['| ' + ' | '.join(row) + ' |' for row in values]])


def render():
    wei.verify()
    _, history = wei.read_history()
    base = wei.DEFAULT_SOURCE.parents[2]
    pool = base / 'checks/derived/paper_top100.csv'
    check(file_hash(pool) == '50dc17b2bb9045f8a705d3d8f50417e5e982b9f7b51cef7b9308bfa21cbfbb08',
          'unrecognized method pool')
    original = [r for r in rows(pool) if r['track'] in ('chemical_single', 'chemical_combo')]
    selected = {(r['dataset'], r['method']): r for r in history}
    excluded = {(d, 'PRnet') for d in wei.COVERAGE}
    check(len(original) == 33 and {(r['dataset'], r['method']) for r in original} == selected.keys() | excluded,
          'incomplete chemical method pool')
    parts = ['# T1 · 分协议文献对照（开发参考，不合榜）',
             '[任务页](../README.md) · [证据类型](README.md) · [核对与生成](../../../../analysis/reference_checks/chemical_tables.py)',
             '## Wei 等 · 化学条件泛化',
             '### 论文标注的前三名',
             '[原印标签](../references/wei_scperturbench_nm2025/tables/printed_ranks.csv)是名次，不是绝对成绩。'
             '† 表示划分待核；保留原印次序，不删除后顺延。']
    ranks = rows(base / 'tables/printed_ranks.csv')
    for figure, name in [('Fig.5a', '单药'), ('Fig.5b', '组合')]:
        labels = {}
        for r in ranks:
            if r['figure'] == figure:
                labels.setdefault(r['field'], {})[r['rank_as_printed']] = r['method'] + ('†' if r['status'] == 'split_review' else '')
        parts.append(table([f'{figure} · {name}', '第 1', '第 2', '第 3'],
                           [[metric, *(group[i] for i in '123')] for metric, group in labels.items()]))
    parts.extend(['### 公开旧表 · Top100 同键均值',
                  '[原方法池](../references/wei_scperturbench_nm2025/checks/derived/paper_top100.csv)共 33 组，'
                  'PRnet 第三划分疑似重复第二划分，4 组标「—」，不参与下表统计；非作者撤稿。'
                  '[同键表](../references/wei_scperturbench_nm2025/checks/chemical/replay/historical.csv)含 29 组、174 个值。'
                  '单药覆盖 854/1,008，组合单列。按条件与划分的共同键等权，非独立分子数；无逐键误差项，不补区间。',
                  '保留有符号 `cor`；组合原印 PCC-delta 第一为 baseReg，但同键 `cor` 均值最高为 baseMLP。'
                  '二者不能互换。`wasserstein` 不等于项目经验 W1，`DEG_score` 不反推基因数。'
                  '见[指标差异](../references/wei_scperturbench_nm2025/upstream/CODE_AUDIT.md)。'])
    for dataset, (common, union, _) in wei.COVERAGE.items():
        values = []
        for r in original:
            if r['dataset'] != dataset:
                continue
            key = dataset, r['method']
            values.append([r['method'], *(['—'] * len(wei.COLS) if key in excluded else
                                          [f'{selected[key][k]:.6g}' for k in wei.COLS])])
        headers = [f'{dataset} · {common}/{union}', *[k + (' ↑' if k in ('cor', 'DEG_score') else ' ↓') for k in wei.COLS]]
        parts.append(table(headers, values))
    parts.append('这些是已核历史表，不是从预测独立计分。正式目录未收录[补充原件与图 5 制图底表](../references/wei_scperturbench_nm2025/supplement_register.csv)，'
                 '不据此宣称整篇覆盖。Top5000 档的[公式及缺件核对](../references/wei_scperturbench_nm2025/checks/chemical/replay/table_checks.csv)另列，不套用 Top100 均值。')
    return '\n\n'.join(parts) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        check(TARGET.read_text(encoding='utf-8') == render(), 'T1 reference tables differ from verified sources')
        print('Verified: 42 printed ranks; 29 paired groups + 4 excluded')
    else:
        print(render(), end='')
