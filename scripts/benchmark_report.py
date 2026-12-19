"""Read completed, fixed runs only. Build a six-task workbook and a Markdown report."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pddgen.evaluation import TASKS
from pddgen.evaluation.cli import load
from pddgen.evaluation.validation import check
from pddgen.data.artifacts import file_hash


ROOT = Path(__file__).resolve().parents[1]
DPB = ROOT/'runs/drug_blind_v1'
SCI = ROOT/'runs/sciplex_v2'
HCC = ROOT/'runs/hcc_external_v1'
P,R,G,S,D,M = TASKS
NA = '未能判定'
METRICS = ['变化量 Pearson ↑','前 5 实测响应余弦 ↑','真条件相对错配增量 ↑',
           '前 5 选择性药敏富集 ↑','未提示模块余弦 ↑','实测命中骨架数 ↑']


def sc(task,ref,metric,arm='model'):
    root = SCI/'evaluation'/task/ref
    report = load(root/'summary.json')
    check(file_hash(root/'summary.json') == load(root/'sha256.json')['summary.json'], 'changed replay report')
    return report['results'][arm]['strata'][0]['metrics'][metric]['estimate']


def tables():
    original = load(ROOT/'reports/dpb_sources.json')
    public = load(ROOT/'reports/published_comparators.json')
    scored = load(DPB/'scored/summary.json')
    replay = load(DPB/'matched_replay/summary.json')
    check(len(load(DPB/'replay.json'))==10 and max(x['max_abs_error'] for x in load(DPB/'replay.json').values())==0,
          'incomplete weight replay')
    check(len(load(SCI/'replay.json'))==7,'incomplete development replay')
    check(file_hash(HCC/'predictions.json')==file_hash(HCC/'replay.json'), 'different case replay')
    case = load(HCC/'summary.json')
    catalog = load(DPB/'catalog_scored/summary.json')
    check(sum(f['rows'] for f in scored['folds'])==78453 and len(scored['folds'])==5, 'missing fold')
    cells, text = {}, {}
    for task in TASKS:
        cells[task]=[]
    def add(task,source,method,endpoint,value,scope,note):
        cells[task].append([source,method,endpoint,NA if value is None else value,scope,note])
    means = replay['means']
    n = sum(x['queries'] for x in replay['folds'])
    for name, arm, kind in [('PDDGen','full','本次训练'), ('去分子重训','no_action','本次对照'),
                            ('XPert','XPert','公开预测复算'),('仅对照 MLP','MLP','公开预测复算')]:
        m = means[arm]
        add(P,kind,name,METRICS[0],m['PCC_DEG'],'78,453 条｜五折等权',
            f"板内相关 {m['PCC_within']:.4f}；逐样本 RMSE {m['RMSE']:.4f}")
        add(R,kind,name,METRICS[1],m['auxiliary_cosine5'],f'{n:,} 次｜库 10–49 项',
            '额外诊断：查询与候选无共同药物或对照向量；非作者原榜。')
    for name in ['TranSiGen','DeepCE','PertDiT','PRnet','MultiDCP','CIGER']:
        add(P,'公开折表',name,METRICS[0],original['bai'][name]['Full']['pcc_deg_mean']['mean'],
            'Bai 主表｜五折等权','保留发布者处理和输入；未重训，未复算其预测矩阵。')
    for key, label, note in [('chemistry_with_interaction','UnDetect 结构版','使用 Morgan 指纹和上下文交互；不是本地复跑。'),
                             ('all_views_with_interaction','UnDetect 四视图','含靶点、机制及形态等额外输入；非同输入预算。'),
                             ('ensemble','UnDetect + XPert','集成方法，包含额外视图，不能当单一结构模型的成绩。')]:
        add(P,'论文原报',label,METRICS[0],original['undetect'][key]['pcc_deg_mean']['mean'],'L1000｜公开五折',note)
    for task,metric,ref,refname in [(P,'delta_pcc','no_action','去分子重训'),(R,'measured_cosine_at_k','random','随机排序')]:
        for arm,method,name in [('model',ref,'PDDGen'),('reference',ref,refname),('reference','ridge','指纹岭回归')]:
            add(task,'开发实测' if arm=='model' else '本次对照',name,METRICS[0 if task==P else 1],sc(task,method,metric,arm),
                'sci-Plex｜442 组' if task==P else 'sci-Plex｜56 查询','按骨架分组；与上方 L1000 分开。')
    for task,primary in [(G,'conditional_gain'),(M,'measured_hit_scaffolds')]:
        add(task,'本次训练','PDDGen',METRICS[2 if task==G else 5],sc(task,'prior',primary),'28 查询｜14 骨架',
            '独立评分器未校准，错配对照不能自证有效。' if task==G else '84 个计划选测位中选出 70 项；无独立实测匹配。不是零命中。')
        for arm,name in [('model','PDDGen'),('reference','独立先验采样')]:
            for metric,title in [('validity','合法率 ↑'),('valid_unique_yield','合法且去重产率 ↑'),('top_k_fill','前 5 填充率 ↑'),
                                 ('selected_scaffolds','入选骨架数 / 查询 ↑'),('score_calls','平均实际评分数')]:
                add(task,'结构诊断' if arm=='model' else '本次对照',name,title,sc(task,'prior',metric,arm),
                    '每臂 28 × 128 次','主臂单列；非法、未终止和重复尝试均计入。评分数为实际调用，不是上限。')
    for i,name in enumerate(['多种群投影','独立抽样']):
        add(M,'封闭库诊断',name,'方向命中骨架 / 查询 ↑',catalog['means'][i][0],f'{n:,} 次｜各查 9 选 3',
            '只在有实测的固定库评价，方向余弦 ≥ 0.10；不是新分子实验。')
    for key,label in [('complete','全库'),('unseen','去开发重合')]:
        s=case['screening'][key]
        for arm,method in [('model','PDDGen'),('random','随机排序')]:
            for stat,title in [('enrichment_at_k',METRICS[3]),('sensitivity_auroc','选择性 AUROC ↑')]:
                add(S,'汇总案例' if arm=='model' else '本次对照',method,title,s[arm][stat],f"{label}｜{s['positives']}/{s['n']} 阳性",
                    'HuH-7 对其他六个癌系；非患者队列。' if arm=='model' else '五个排序种子均值，不是五个疾病样本。')
    add(D,'本次训练','PDDGen',METRICS[4],case['generation']['full']['heldout_module_cosine'],'1 份汇总签名',
        '缺独立模块、应激和活力测量，不能用同一模型自评。')
    for arm,name in [('full','PDDGen'),('prior','独立先验采样')]:
        for key,title in [('validity','合法率 ↑'),('top_k_fill','前 5 填充率 ↑'),('selected_scaffolds','入选骨架数 / 种子 ↑')]:
            add(D,'结构诊断' if arm=='full' else '本次对照',name,title,case['generation'][arm]['means'][key],
                '5 种子 × 128 次','同一肝癌汇总目标，不能解释为临床治疗或抗纤维化效果。')
    for task in TASKS:
        for row in public[task]:
            if task==P and 'UnDetect' in row['method']:
                continue
            add(task,'不同协议外参',row['method'],row['metric'],row['value'],row['setting'],row['limitation'])
    text[P]='完整模型未追平 XPert，五折均低于去分子重训。板内相关高于零，说明有区分药物的信号，但不足以改善总体相关。'
    text[R]='公开五折的检索是另设的诊断，未超过 XPert；sci-Plex 骨架留出也低于指纹岭回归。不把机制标签找回率当成实测响应余弦。'
    text[G]='主臂 3,584 次尝试中 358 次合法，逐查询去重后合计 218 项；另有等预算错配臂。生成了合法结构，不代表实现目标表型。'
    text[S]='全库前五命中 3/5，排除开发阶段见过的 35 个母体后，重新取前五命中 1/5。全库 AUROC 低于 0.5，不能认定有稳定选择性。'
    text[D]='164 个基因用于提示。同一汇总签名 640 次尝试中 20 次合法，没有未提示模块和独立风险数据，不能认定疾病逆转成功。'
    text[M]='开放生成的命中骨架数无法验收。另设封闭库实验中，多种群相对独立抽样的配对差异区间跨零，未显示稳定增益。'
    return cells,text,scored,replay,public,original,catalog,case


def build(out):
    import xlsxwriter
    cells,text,scored,replay,public,original,catalog,case=tables()
    out.mkdir(exist_ok=True,parents=True)
    dest=out/'PDDGen_Benchmark.xlsx'
    check(not dest.exists() and not (out/'benchmark_results.md').exists(), 'choose a new report destination')
    book=xlsxwriter.Workbook(dest,{'strings_to_urls':False,'strings_to_formulas':False})
    book.set_properties({'title':'PDDGen | 六项基准实测与外部对照','author':'PDDGen'})
    def fmt(**kw):
        return book.add_format(dict(font_name='Microsoft YaHei',font_size=10,valign='vcenter',text_wrap=True,**kw))
    dark,teal='#13304B','#006859'
    title=book.add_format(dict(font_name='Microsoft YaHei',font_size=17,bold=True,font_color='white',bg_color=dark,valign='vcenter',indent=1))
    sub=fmt(font_color='#214457',bg_color='#E8F3F1',indent=1)
    head=fmt(bold=True,font_color='white',bg_color=teal,align='center')
    foot=fmt(font_color='#835308',bg_color='#FFF2DB',indent=1)
    link=fmt(font_color='#115A9C',underline=True,indent=1)
    plain=[fmt(bg_color=col,font_color=dark,indent=1) for col in ('#F0F5F8','#FFFFFF','#DCF4EC','#FFF2DB')]
    numeric=[fmt(bg_color=col,font_color=dark,align='center',bold=True,num_format='0.0000') for col in ('#F0F5F8','#FFFFFF','#DCF4EC','#FFF2DB')]
    percent=[fmt(bg_color=col,font_color=dark,align='center',bold=True,num_format='0.000%') for col in ('#F0F5F8','#FFFFFF','#DCF4EC','#FFF2DB')]
    def sheet(name,caption,desc,columns,widths):
        ws=book.add_worksheet(name); ws.hide_gridlines(2);ws.freeze_panes(3,1);ws.set_zoom(85)
        ws.set_landscape();ws.set_paper(9);ws.fit_to_pages(1,1);ws.repeat_rows(0,2)
        ws.set_margins(.28,.28,.4,.4);ws.set_footer('&LPDDGen    /    离线实测&R&P / &N')
        ws.set_tab_color(teal if name in TASKS.values() else dark)
        for i,w in enumerate(widths):ws.set_column(i,i,w)
        ws.merge_range(0,0,0,len(columns)-1,caption,title);ws.set_row(0,40)
        ws.merge_range(1,0,1,len(columns)-1,desc,sub);ws.set_row(1,43)
        ws.write_row(2,0,columns,head);ws.set_row(2,28)
        return ws
    summary=sheet('结果总览','PDDGen  /  六项基准实测与公开对照',
        '2026-12-19    •    公开整药五折已完整实测。项目自定义六项协议未获外部签收，未测不记为 0。点击任务名称查看独立结果表。',
        ['任务','当前证据','主要读数','最有用的对照','结论与限制'],[30,23,31,32,57])
    means=replay['means']
    top=[('公开五折实测',f"变化量 PCC {means['full']['PCC_DEG']:.4f}",f"XPert {means['XPert']['PCC_DEG']:.4f}；去分子 {means['no_action']['PCC_DEG']:.4f}"),
         ('留出实测',f"sci-Plex 余弦 {sc(R,'ridge','measured_cosine_at_k'):.4f}",f"指纹岭回归 {sc(R,'ridge','measured_cosine_at_k','reference'):.4f}"),
         ('仅结构',f"合法率 {sc(G,'prior','validity'):.2%}",f"独立采样 {sc(G,'prior','validity','reference'):.2%}"),
         ('汇总案例',f"全库富集 {case['screening']['complete']['model']['enrichment_at_k']:.3f} 倍",f"排除已见后 {case['screening']['unseen']['model']['enrichment_at_k']:.3f} 倍"),
         ('仅结构',f"合法率 {case['generation']['full']['means']['validity']:.3%}（20/640）",f"独立采样 {case['generation']['prior']['means']['validity']:.2%}"),
         ('开放未测／封闭诊断',f"封闭库 {catalog['means'][0][0]:.4f} 骨架/查询",f"独立抽样 {catalog['means'][1][0]:.4f}")]
    md=['# PDDGen 六项基准｜真实数据运行与公开对照','',
        '**结论：没有证据表明当前模型超过已核对的强基线。** 在公开整药五折中，PDDGen 的变化量 Pearson 为 0.6222，低于 XPert 的 0.6315 和去分子重训的 0.6352。完整模型的板内区分能力为 0.0338，不能仅凭总体相关性认定分子分支有效。','',
        '公开基准是五折原生实测；sci-Plex 是自建开发轨；HuH-7 是一份疾病汇总案例。项目自定义六项协议未获外部签收，预测分数不是实验真值。论文高分按输入和任务分别列出，不能统一认定为同协议 SOTA。[复现方法与输入边界](../docs/conditional_metric_runs.md) · [Excel 分表](PDDGen_Benchmark.xlsx) · [五折对照核验](dpb_sources.json) · [文献定位](published_comparators.json)。','']
    for i,(task,name) in enumerate(TASKS.items()):
        row=i+3;summary.set_row(row,76)
        summary.write_url(row,0,"internal:'"+name+"'!A1",link,name)
        for col,x in enumerate((*top[i],text[task]),1):summary.write(row,col,x,plain[i%2])
        ws=sheet(name,name,text[task],['证据类型','方法','读数','结果','数据 / 分母','适用边界'],[20,28,31,19,39,51])
        md.extend(['## '+name,'',text[task],'','| 证据 | 方法 | 指标 | 结果 | 适用范围 |','|---|---|---|---:|---|'])
        for j,values in enumerate(cells[task],3):
            typ,method,metric,value,scope,note=values
            color=3 if value==NA else 2 if method=='PDDGen' else j%2
            rate='率' in metric and '相关' not in metric
            ws.set_row(j,88 if typ=='不同协议外参' else 50)
            for k,field in enumerate(values):
                st=(percent if rate else numeric)[color] if isinstance(field,(float,int)) else plain[color]
                ws.write(j,k,field,st)
            formatted=(f'{value:.3%}' if rate else f'{value:.4f}') if isinstance(value,(float,int)) else value
            if typ=='不同协议外参':
                record=next(r for r in public[task] if r['method']==method)
                method=f"[{method}]({record['source']})"
            if typ in ('论文原报','不同协议外参','封闭库诊断','公开折表') or value==NA:
                scope=scope+' '+note
            if task==P and '板内相关' in note:
                scope=scope+' '+note
            md.append(f'| {typ} | {method} | {metric} | {formatted} | {scope} |')
        ws.autofilter(2,0,len(cells[task])+2,5)
        ws.write_url(3+len(cells[task]),0,"internal:'结果总览'!A1",link,'返回总览')
        md.append('')
    summary.merge_range(10,0,10,4,'绿色底纹为 PDDGen；浅黄为缺失终点。公开预测复算 ≠ 重训；文献高分不是六项同协议 SOTA。不同协议不混排，差值区间见「配对差值」。',foot);summary.set_row(10,38)
    fold=sheet('公开五折','整药五折  /  逐折分数','78,453 对 · 8,276 个药物 ID · 164 个细胞系 · 978 个基因。按公开 ID 留药，不是留出细胞或骨架。五折平均值不按样本数加权。',
               ['折','测试行','完整模型','去分子','XPert','仅对照 MLP','板内：完整','板内：XPert','去歧义后样本','去歧义后 PCC'],[11,14,17,17,16,17,18,18,20,20])
    for i,(a,b) in enumerate(zip(scored['folds'],replay['folds']),3):
        fold.set_row(i,34)
        for k,x in enumerate([a['fold'],a['rows'],a['full']['PCC_DEG'],a['no_action']['PCC_DEG'],b['XPert']['PCC_DEG'],b['MLP']['PCC_DEG'],a['full']['PCC_within'],b['XPert']['PCC_within'],a['clean_rows'],a['full']['clean_PCC_DEG']]):
            fold.write(i,k,x,plain[i%2] if k in (0,1,8) else numeric[i%2])
    fold.set_row(8,34);fold.write(8,0,'汇总',plain[2])
    for k in range(1,10):
        from xlsxwriter.utility import xl_col_to_name
        col=xl_col_to_name(k);calc='SUM' if k in (1,8) else 'AVERAGE'
        values=[78453,scored['full']['PCC_DEG']['mean'],scored['no_action']['PCC_DEG']['mean'],replay['means']['XPert']['PCC_DEG'],replay['means']['MLP']['PCC_DEG'],scored['full']['PCC_within']['mean'],replay['means']['XPert']['PCC_within'],78274,scored['full']['clean_PCC_DEG']['mean']]
        fold.write_formula(8,k,f'={calc}({col}4:{col}8)',plain[2] if k in (1,8) else numeric[2],values[k-1])
    fold.merge_range(10,0,10,9,'板内指标：对照向量相同者归组，同药先聚合，至少两个测试药，再分别居中。共 67,701 行、67,680 个有效组内药物单元。去歧义是排除不能按单母体确认的 57 个 ID。',sub);fold.set_row(10,42)
    dif=sheet('配对差值','完整模型减对照  /  配对区间','正值表示 PDDGen 更高。区间仅反映固定训练和划分下的抽样误差。封闭库、检索和五折是不同任务，不能合并分数。',
              ['数据','指标','对照','平均差值','95% 下界','95% 上界','分组规则'],[28,29,25,16,16,16,42])
    items=[]
    for alias, method in [('no_action','去分子'),('XPert','XPert'),('MLP','仅对照 MLP')]:
        for key,metric in [('PCC_DEG','变化量 Pearson'),('PCC_within','板内 Pearson'),('auxiliary_cosine5','附加检索余弦')]:
            d=replay['model_minus'][alias+'_'+key];items.append(['公开五折',metric,method,d['estimate'],*d['ci95'],'折内按药物重抽 2,000 次'])
    for task,ref,method in [(P,'no_action','去分子'),(P,'ridge','指纹岭回归'),(R,'random','随机排序'),(R,'ridge','指纹岭回归')]:
        d=load(SCI/'evaluation/primary.json')[task+'/'+ref]['estimates']['model_minus_reference']
        items.append(['sci-Plex 骨架留出','变化量 Pearson' if task==P else '前 5 实测余弦',method,d['estimate'],*d['interval'],'按骨架重抽 1,000 次'])
    items.append(['封闭库','方向命中骨架 / 查询','独立抽样',catalog['means'][0][0]-catalog['means'][1][0],*catalog['ci95'],'折内按查询药物重抽 2,000 次'])
    md.extend(['## 配对差值与复核','', '| 数据 | 指标 | 对照 | 本模型减对照 | 95% 区间 |','|---|---|---|---:|---|'])
    for j,row in enumerate(items,3):
        dif.set_row(j,32)
        for k,v in enumerate(row):dif.write(j,k,v,numeric[j%2] if isinstance(v,float) else plain[j%2])
        md.append(f'| {row[0]} | {row[1]} | {row[2]} | {row[3]:+.5f} | [{row[4]:+.5f}, {row[5]:+.5f}] |')
    urls=[('公开基准','公开折与 ID',original['sources']['bai_release']),('公开基准','配对矩阵',original['sources']['xpert_data']),
          ('公开基准','原表逐折数值',original['sources']['bai_folds']),('公开基准','原始计分实现',original['sources']['bai_evaluation']),
          ('公开基准','UnDetect',original['sources']['undetect_paper']),('开发数据','sci-Plex 3','https://zenodo.org/records/24660655'),
          ('疾病案例','GSE10842 上调集','https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/ACEVEDO_LIVER_CANCER_UP.html'),
          ('疾病案例','GSE10842 下调集','https://www.gsea-msigdb.org/gsea/msigdb/human/geneset/ACEVEDO_LIVER_CANCER_DN.html'),
          ('疾病案例','ChEMBL 37 / Sanger','https://www.ebi.ac.uk/chembl/api/data/source/5.json')]
    urls.extend((TASKS[task],r['method'],r['source']) for task,records in public.items() for r in records)
    refs=sheet('证据出处','数据、论文与公开代码','点选右列进入发布源。文献外参的具体图表、输入差异、适用边界见对应任务页。', ['任务','方法或数据','原始网址'],[32,48,92])
    for j,(name,what,url) in enumerate(urls,3):
        refs.set_row(j,41 if len(url)>120 else 29);refs.write(j,0,name,plain[j%2]);refs.write(j,1,what,plain[j%2]);refs.write_url(j,2,url,link,url)
    md+=['','五折中 PDDGen 与去分子模型的 10 份权重回放最大绝对误差为 0。公开 XPert 和 MLP 的 10 份预测及其测试顺序、控制、各自原生真值均通过 SHA-256 复核。sci-Plex 的 7 组模型输出去掉耗时后完全一致，肝癌案例重算输出逐字节一致。区间为固定划分和训练下的配对重抽，不包括重新训练、共享库及新疾病队列的不确定性。','',
          f"[公开折表]({original['sources']['bai_folds']}) · [发布预测]({original['sources']['bai_release']}) · [UnDetect 原文]({original['sources']['undetect_paper']}) · [项目协议与限制](../docs/offline_evaluation.md)", '']
    book.close()
    with (out/'benchmark_results.md').open('x',encoding='utf-8') as f:f.write('\n'.join(md))
    print(dest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    build(p.parse_args().out)
