"""Render sealed chemical figure statistics. No models, raw matrices, scoring or ranking."""
import argparse
import csv
import json
from pathlib import Path

from pddgen.data.artifacts import file_hash, save
from pddgen.evaluation.validation import check
from .chemical_inputs import GROUPS, LEVELS, PANELS, SIZES, load_frozen


INK, DARK, MUTED, BG = '#153550', '#123048', '#526B7B', '#F0F5F8'
TEAL, ORANGE = '#007668', '#B45128'
PALETTE = ('#15699B', '#D27825', '#16856B', '#AF5481', '#6347A1',
           '#226660', '#7E610A', '#595A76', '#A32E4B', '#445C2F')
TITLES = {
    'PP-F05': ('单药响应  /  跨三个细胞系的表现', 'Single compounds  /  Three cell lines'),
    'PP-F23': ('组合药响应  /  同一批测试条件上的表现', 'Combinations  /  Matched test conditions'),
    'PP-F10': ('规模变化  /  用时与 CPU 内存', 'Scaling  /  Runtime and CPU memory'),
    'PP-F09': ('技术干扰  /  噪声和稀疏度', 'Technical variation  /  Noise and sparsity'),
    'PP-F24': ('A549  /  真实响应强度与预测误差', 'A549  /  Response strength and prediction error'),
}
ORIGINS = {
    'historical_only': ('作者公开表再统计   /   非论文总榜', 'Published table summaries   /   Not ranks'),
    'synthetic_test': ('合成测试   /   非实测成绩', 'Synthetic test   /   Not measured performance'),
    'candidate_only': ('候选方法   /   独立评测，非正式榜单', 'Candidate methods   /   Not an official ranking'),
}
LABEL = {
    'mse': ('MSE ↓', 'MSE ↓'), 'cor': ('有符号相关 ↑', 'Signed correlation ↑'),
    'edistance': ('E-distance ↓', 'E-distance ↓'), 'wasserstein': ('Wasserstein ↓', 'Wasserstein ↓'),
    'sym_kldiv': ('对称 KL 转换值 ↓', 'Transformed KL ↓'), 'DEG_score': ('DEG_score ↑', 'DEG_score ↑'),
    'delta_pcc': ('PCC-delta ↑', 'PCC-delta ↑'), 'energy_l2': ('E · L2 ↓', 'E · L2 ↓'),
    'w1_unregularized': ('经验 W1 ↓', 'Empirical W1 ↓'), 'kl_sym_log2': ('对称 KL 转换值 ↓', 'Sym. KL (log2) ↓'),
    'common_degs_rebuilt': ('重建 DEG 交集率 ↑', 'Rebuilt DEG overlap ↑'),
}


def _frame(fig, name, kind, note, lang):
    color = TEAL if kind == 'historical_only' else ORANGE
    fig.text(.04, .948, f'{name}     ·     FIG. {PANELS[name]}     /     {ORIGINS[kind][lang]}',
             fontsize=11, color=color, weight='bold')
    fig.text(.04, .876, TITLES[name][lang], fontsize=20, color=DARK, weight='bold')
    fig.text(.04, .818, note, fontsize=10, color=MUTED)
    if kind == 'synthetic_test':
        fig.text(.5, .44, 'SYNTHETIC   /   TEST ONLY', ha='center', rotation=15, alpha=.08,
                 fontsize=35, color=ORANGE, weight='bold')


def _clean(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis='both', labelsize=9, colors=MUTED, length=0, pad=5)
    ax.set_axisbelow(True)


def _overview(fig, p, name, kind, lang):
    from matplotlib.lines import Line2D

    rows = {(r['method'], r['metric']): r for r in p['rows']}
    methods = list(dict.fromkeys(m for m, _ in rows))
    n, datasets = len(methods), p['datasets']
    multi = len(datasets) > 1
    fig.set_size_inches(17, max(6, 4.2 + .55 * n))
    axes = fig.subplots(1, 6)
    fig.subplots_adjust(left=.133, right=.975, wspace=.18, top=.697, bottom=.195)
    if kind == 'historical_only':
        cover = '   /   '.join(f"{d.removeprefix('sciplex3_')}  {p['coverage'][d][0]} / {p['coverage'][d][1]}"
                              for d in datasets)
        note = (f'Top 100   ·   共同条件键 / 公开条件键：  {cover}     ·     仅作历史核查，已隔离 PRnet',
                f'Top 100   ·   Common / published conditions:  {cover}     ·     PRnet excluded')[lang]
    else:
        note = ('Top 100   ·   按预设查询统计；缺失、不支持或不可评的指标标为 NA，不参与综合排名。',
                'Top 100   ·   Fixed query set. Missing, unsupported or undefined metrics remain NA.')[lang]
    _frame(fig, name, kind, note, lang)
    for j, (key, ax) in enumerate(zip(p['metrics'], axes, strict=True)):
        _clean(ax)
        ax.set_title(LABEL[key][lang], pad=15, color=INK, fontsize=10.5, weight='bold')
        ax.set_ylim(n - .5, -.5)
        ax.set_yticks([])
        ax.grid(axis='x', color='#D5E1E8', lw=.65)
        ax.locator_params(axis='x', nbins=3)
        ax.set_xmargin(.12)
        for i, method in enumerate(methods):
            r = rows[method, key]
            if i % 2 == 0:
                ax.axhspan(i - .5, i + .5, color=BG, zorder=-2)
            if j == 0:
                ax.text(-.07, i, method, transform=ax.get_yaxis_transform(), ha='right', va='center',
                        fontsize=10.5, color=INK)
            if r['estimate'] is None:
                ax.text(.5, i, 'NA', transform=ax.get_yaxis_transform(), va='center', ha='center', color=MUTED)
            elif multi:
                for k, value in enumerate(r['values']):
                    ax.plot(value, i + .16, 'o', ms=5, color=PALETTE[k], alpha=.85)
                ax.errorbar(r['estimate'], i - .13, xerr=r['sem'], fmt='D', color=DARK, ms=4, lw=1.45, capsize=3)
            else:
                ax.plot(r['estimate'], i - .1, 'D', color=TEAL, ms=5)
                ax.text(.5, i + .22, f"{r['estimate']:.5g}", transform=ax.get_yaxis_transform(),
                        va='center', ha='center', color=MUTED, fontsize=9)
        if not any(rows[m, key]['estimate'] is not None for m in methods):
            ax.set_xticks([])
        elif key in ('cor', 'delta_pcc'):
            ax.axvline(0, c='#90A5B2', lw=.9, ls='--')
    if multi:
        summary = ('跨数据集等权均值 ± SEM，n=3', 'Equal dataset mean ± SEM, n=3')[lang]
        legend = [Line2D([0], [0], marker='D', lw=1.2, color=DARK, label=summary)]
        legend.extend(Line2D([0], [0], marker='o', lw=0, color=PALETTE[i], label=d.removeprefix('sciplex3_'))
                      for i, d in enumerate(datasets))
        fig.legend(handles=legend, loc='lower left', bbox_to_anchor=(.035, .065), ncol=4,
                   frameon=False, labelcolor=INK, fontsize=10)
    else:
        fig.text(.04, .095, ('一个组合数据集，不计算跨数据集 SEM。组合评测文件也包含单项条件。',
                             'One combination dataset, including single conditions. No cross-dataset SEM.')[lang],
                 color=INK, fontsize=10)
    fig.text(.04, .036, ('各列使用独立横轴，箭头表示优化方向。按方法名列示，不将名次、展示分与原始值混用。',
                         'Independent axes; arrows show the preferred direction. Alphabetical order, not ranks.')[lang],
             fontsize=9.5, color=MUTED)


def _traces(fig, p, name, kind, lang):
    scale, rows = name == 'PP-F10', p['rows']
    methods = sorted({r['method'] for r in rows})
    check(len(methods) <= len(PALETTE), 'too many series; split the figure first')
    if scale:
        items = [('minutes', ('运行时间 / min', 'Runtime / min')[lang], None),
                 ('cpu_gb', ('CPU 内存 / GB', 'CPU memory / GB')[lang], None)]
        note = ('同一硬件和预算；失败与 OOM 不填零。', 'Same hardware and budget. Failures are not zeros.')[lang]
    else:
        factors = {'noise': ('噪声', 'Noise'), 'sparsity': ('稀疏度', 'Sparsity')}
        items = [(key, LABEL[key][lang] + '  ·  ' + title[lang], factor)
                 for key in ('delta_pcc', 'mse') for factor, title in factors.items()]
        note = ('两类干扰分开分析；均值与相关来自封存输入，非生物变异测试。',
                'Separate technical effects, not biological variability. Statistics are read from the sealed input.')[lang]
    missing = sum(r['status'] != 'ok' for r in rows)
    if missing:
        note += (f'   留空 {missing}/{len(rows)} 个测点。', f'   Missing points: {missing}/{len(rows)}.')[lang]
    fig.set_size_inches(13.2 if scale else 16, 6)
    axes = fig.subplots(1, len(items))
    fig.subplots_adjust(left=.065, right=.975, top=.68, bottom=.25, wspace=.32)
    _frame(fig, name, kind, note, lang)
    ticks = SIZES if scale else LEVELS
    for ax, (metric, label, factor) in zip(axes, items, strict=True):
        _clean(ax)
        ax.grid(axis='y', color='#D5E1E8')
        ax.set_title(label, fontsize=12, color=INK, pad=12)
        for i, method in enumerate(methods):
            lookup = {r['cells' if scale else 'level']: r[metric] for r in rows
                      if r['method'] == method and (scale or r['factor'] == factor)}
            ax.plot(range(len(ticks)), [lookup[t] for t in ticks], 'o-', ms=4.8, lw=1.7,
                    color=PALETTE[i], label=method)
        ax.set_xticks(range(len(ticks)), [f'{t // 1000}k' if scale else str(t) for t in ticks])
        xlabel = ('细胞数（离散档位）', 'Cell count (discrete)') if scale else ('强度（离散档位）', 'Level (discrete)')
        ax.set_xlabel(xlabel[lang], color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower left', bbox_to_anchor=(.035, .045),
               ncol=min(len(methods), 5), frameon=False)


def _strength(fig, p, name, kind, lang):
    models = p['models']
    check(len(models) <= len(PALETTE), 'too many series; split the figure first')
    height = 6.8 + .4 * ((len(models) - 1) // 2)
    fig.set_size_inches(11.2, height)
    ax = fig.subplots()
    fig.subplots_adjust(left=.105, right=.945, top=.725, bottom=1 - 5.13 / height)
    _clean(ax)
    ax.grid(color='#DBE5EC', lw=.75)
    note = ('每个点对应一个有效查询。阴影为线性拟合均值的 95% 逐点区间；双侧 Pearson，未经多重校正。',
            'One point per query. Pointwise 95% CI for the fitted mean; two-sided Pearson, unadjusted.')[lang]
    _frame(fig, name, kind, note, lang)
    for k, (method, model) in enumerate(models.items()):
        points = [v for v in p['rows'] if v['method'] == method]
        x, y, lo, hi = zip(*model['line'])
        color = PALETTE[k]
        ax.scatter([v['strength'] for v in points], [v['mse'] for v in points], color=color, s=20, alpha=.78)
        ax.fill_between(x, lo, hi, color=color, alpha=.12)
        label = f"{method}    n={model['n']}    r={model['r']:.3f}    p={model['p']:.3g}"
        ax.plot(x, y, color=color, label=label)
    ax.set_xlabel(('评价端提供的响应强度', 'Evaluator-provided response strength')[lang], color=INK)
    ax.set_ylabel('MSE', color=INK)
    fig.legend(loc='lower left', bbox_to_anchor=(.04, .035), frameon=False, ncol=2)


def draw(source, output):
    """Render only sealed panels to a new output directory, recording all five statuses."""
    bundle, input_hash = load_frozen(source, with_sha=True)
    output = Path(output)
    check(not output.resolve().is_relative_to(Path(source).resolve()), 'do not write into a sealed bundle')
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure

    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'SimHei')
    font = next((name for name in fonts if name in available), 'DejaVu Sans')
    lang = int(font == 'DejaVu Sans')  # English labels on hosts without a Chinese typeface.
    style = {'font.family': font, 'font.size': 10, 'axes.unicode_minus': False, 'text.parse_math': False,
             'text.usetex': False, 'svg.hashsalt': 'wei-chem-v1', 'svg.fonttype': 'path', 'savefig.facecolor': 'white'}
    results = dict.fromkeys(PANELS, 'no_frozen_input')
    receipt = {k: v for k, v in bundle.items() if k != 'panels'}
    receipt.update(input_sha256=input_hash, renderer_sha256=file_hash(__file__), font=font)
    output.mkdir(parents=True, exist_ok=False)
    with rc_context(style):
        for name, source_figure in PANELS.items():
            if name not in bundle['panels']:
                continue
            panel = bundle['panels'][name]
            render = _overview if name in GROUPS else _strength if name == 'PP-F24' else _traces
            fig = Figure()
            dst = output / name
            dst.mkdir()
            try:
                render(fig, panel, name, bundle['origin'], lang)
                fig.savefig(dst / f'{name}.png', dpi=300, bbox_inches='tight')
                fig.savefig(dst / f'{name}.svg', metadata={'Date': None}, bbox_inches='tight')
            finally:
                fig.clear()
            with (dst / 'data.csv').open('x', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, list(panel['rows'][0]))
                writer.writeheader()
                for row in panel['rows']:
                    writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
            if 'models' in panel:
                save(dst / 'fit.json', panel['models'])
            outputs = {p.name: file_hash(p) for p in sorted(dst.iterdir())}
            metadata = {k: v for k, v in panel.items() if k not in ('rows', 'models')}
            save(dst / 'receipt.json', dict(receipt, task_figure=name, source_figure=source_figure,
                                            statistics=metadata, outputs=outputs))
            results[name] = 'rendered'
    save(output / 'status.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    print(draw(args.source, args.out))
