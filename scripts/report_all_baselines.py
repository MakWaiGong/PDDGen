"""Combine the local baseline inventories and locked scores. No training or network."""
from pathlib import Path
import argparse
import json
import math
import statistics
import unicodedata

import openpyxl
import xlsxwriter


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
MAP = ROOT / 'pdd_map_20261218'
RUNS = ROOT / 'runs'
BLANK = '—'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(sheet, lo, hi):
    for n in range(lo, hi+1):
        cells = sheet[n]
        yield [c.value for c in cells], next((c.hyperlink.target for c in cells if c.hyperlink and c.hyperlink.target), '')


def fmt(x, rate=False):
    if x is None:
        return BLANK
    if isinstance(x, (float,int)):
        return f'{x:.3%}' if rate else f'{x:.4f}'
    return str(x)


def layout_height(values, widths):
    def lines(value,w):
        return sum(max(1,math.ceil(sum(2 if unicodedata.east_asian_width(ch) in 'WF' else 1 for ch in s)/max(4,w-4)))
                   for s in str(value).split('\n'))
    return max(32, 11 + 16 * max(lines(x,w) for x,w in zip(values,widths)))


class Report:
    def __init__(self, path):
        self.book=xlsxwriter.Workbook(path,{'strings_to_formulas':False,'strings_to_urls':False})
        self.book.set_properties({'title':'PDDGen / 全部基线与自研实测','author':'PDDGen'})
        self.formats={}

    def style(self,color='#EFF4F7',bold=False,number=None,link=False):
        key=color,bold,number,link
        if key not in self.formats:
            opts=dict(font_name='Microsoft YaHei',font_size=10,bg_color=color,text_wrap=True,
                      font_color='#125E98' if link else '#13324A',underline=link,bold=bold,
                      align='center' if number else 'left',valign='vcenter',indent=0 if number else 1)
            if number:
                opts['num_format']=number
            self.formats[key]=self.book.add_format(opts)
        return self.formats[key]

    def sheet(self,name,subtitle,headers,widths,anchor=2,tab='#007361'):
        s=self.book.add_worksheet(name)
        s.hide_gridlines(2);s.set_zoom(83);s.freeze_panes(3,anchor);s.set_tab_color(tab)
        s.set_landscape();s.set_paper(8);s.fit_to_pages(1,0);s.repeat_rows(0,2)
        s.set_margins(.24,.24,.4,.4);s.set_footer('&LPDDGen  /  公开结果与实测&R&P / &N')
        last=len(widths)-1
        for i,w in enumerate(widths):
            s.set_column(i,i,w)
        title=self.book.add_format(dict(font_name='Microsoft YaHei',font_size=16,bold=True,font_color='white',
                                        bg_color='#132F49',valign='vcenter',indent=1))
        s.merge_range(0,0,0,last,'PDDGen    /    '+name,title);s.set_row(0,38)
        s.merge_range(1,0,1,last,subtitle,self.style('#E2F2EF'));s.set_row(1,40)
        hd=self.book.add_format(dict(font_name='Microsoft YaHei',font_size=10,bold=True,font_color='white',
                                     bg_color=tab,align='center',valign='vcenter',text_wrap=True))
        s.write_row(2,0,headers,hd);s.set_row(2,33)
        return s,widths

    def write(self,ws,i,data,*,own=(),rates=(),url='',yellow=False,green=False):
        s,widths=ws
        s.set_row(i,layout_height(data,widths))
        for c,v in enumerate(data):
            color='#FFF3DC' if yellow else ('#F1F5F8' if i%2 else '#FFFFFF')
            if green or c in own:
                color='#DBF2E9' if v not in (None,BLANK) else '#EDF0F3'
            spec=None
            if isinstance(v,(int,float)):
                spec='0.000%' if c in rates else '0.0000'
            if c==len(data)-1 and url:
                s.write_url(i,c,url,self.style(color,link=True),v or '来源')
            else:
                s.write(i,c,BLANK if v is None else v,self.style(color,c in own or green,spec))

    @staticmethod
    def end(ws,n):
        s,widths=ws
        s.autofilter(2,0,n+2,len(widths)-1)
        s.write_url(n+4,0,"internal:'全部基线总览'!A1",None,'返回总览')


def build(out):
    old=openpyxl.load_workbook(next(MAP.glob('PDDGen*20261218.xlsx')),data_only=True).worksheets
    evidence=openpyxl.load_workbook(next(MAP.glob('*40*.xlsx')),data_only=True).worksheets[1]
    main=openpyxl.load_workbook(REPORTS/'PDDGen_Benchmark.xlsx',data_only=True).worksheets
    paired=openpyxl.load_workbook(REPORTS/'PDDGen_SOTA_vs_Ours.xlsx',data_only=True).worksheets[1]
    pub=read(REPORTS/'dpb_sources.json')
    ref=read(REPORTS/'published_comparators.json')
    dpb=read(RUNS/'drug_blind_v1/matched_replay/summary.json')
    primary=read(RUNS/'drug_blind_v1/scored/summary.json')
    hcc=read(RUNS/'hcc_external_v1/summary.json')
    sci={k:read(RUNS/f'sciplex_v2/evaluation/{k}/prior/summary.json') for k in ('conditional_generation','population_search')}
    links={r[1]:url for r,url in rows(old[12],5,30)}
    tasks=[s.title for s in main[1:7]]
    assert len(tasks)==6 and len(pub['bai'])==8 and len(ref)==6
    output=out/'PDDGen_All_Baselines.xlsx';note=out/'PDDGen_All_Baselines.md'
    out.mkdir(exist_ok=True,parents=True)
    if output.exists() or note.exists():
        raise FileExistsError('Choose a new destination to avoid overwriting a previous report')
    report=Report(output)
    index=report.sheet('全部基线总览','全部＝项目登记与已核查的各任务对照，不是全领域穷举。点击蓝色名称进入分表。绿色为我们的值；灰色横线为没有同口径数值。',
                       ['任务或附表','PDDGen 本次结果','覆盖的方法与变体','如何解读','打开'],[28,39,69,45,13],1,'#1C536F')
    entries=[[] for _ in tasks]
    def add(t,method,scope,metric,value,ours,kind,explain,url='',rate=False,diff=False):
        entries[t].append((method,scope,metric,value,ours,kind,explain,url,rate,diff))
    def local(t,i):
        return main[t+1].cell(i,4).value

    # Aligned scores from the last report. Do not compute differences across studies.
    for rec,_ in rows(paired,4,paired.max_row):
        task,scope,metric,method,value,ours,gap,kind=rec
        if kind=='公开折表':
            continue  # All published fold rows are included exactly once below.
        t=tasks.index(task)
        explanation='同一批数据计分；不是外部方法的本地重训。' if kind=='公开预测复算' else '本次实验内部对照，不是文献 SOTA。'
        if '封闭库' in scope:
            explanation='9 次查表选 3 个；差值区间跨零，不能据此断定有增益。'
        if '结构' in scope:
            explanation='仅反映结构质量，不是功能命中。'
        if t==3:
            explanation='HuH-7 单个汇总案例。随机排序为五种子均值，非五个独立患者。'
        if t==1 and 'L1000' in scope:
            explanation='4,058 次追加检索；仅重排公开预测，不是原论文检索分数。'
        add(t,method,scope,metric,value,ours,kind,explanation,pub['sources']['bai_release'] if kind=='公开预测复算' else '',
            '率' in metric,True)
    add(1,'仅对照 MLP','L1000 追加检索','前 5 实测响应余弦 ↑',dpb['means']['MLP']['auxiliary_cosine5'],
        dpb['means']['full']['auxiliary_cosine5'],'公开预测复算','同一批 4,058 条查询；不是作者的原始检索任务。',pub['sources']['bai_release'],diff=True)
    for i,method,reason in [(2,'同层错配对照','没有通过独立校准的响应评分器。'),
                            (4,'独立先验采样','未取得独立模块响应和风险终点。'),
                            (5,'独立先验采样','开放式生成的 84 个计划选测位只有 70 个候选，无匹配测量。')]:
        entries[i].insert(0,(method,'主指标',main[i+1].cell(4,3).value,None,None,'无法验收',reason,'',False,False))
    for key,label in [('XPert','XPert'),('MLP','仅对照 MLP'),('no_action','去分子重训')]:
        for mname,metric in [('PCC_within','板内 PCC ↑'),('RMSE','变化量 RMSE ↓')]:
            add(0,label,'L1000 整药五折',metric,dpb['means'][key][mname],dpb['means']['full'][mname],
                '本次对照' if key=='no_action' else '公开预测复算','板内按对照块分别居中；RMSE 按样本求根后平均。',
                pub['sources']['bai_release'] if key!='no_action' else '',diff=True)
    for model,arms in pub['bai'].items():
        for variant,r in arms.items():
            if model in ('XPert','MLP') and variant=='Full':
                continue
            alias={'Full':'','Zero':' · 置零重训','Shuffle':' · 置换重训'}[variant]
            ours=local(0,4 if variant=='Full' else 5) if variant!='Shuffle' and model not in ('PRnet','PertDiT') else None
            add(0,model+alias,'L1000 整药五折','变化量 PCC ↑',r['pcc_deg_mean']['mean'],ours,'公开折表',
                pub['bai_inputs'][model]+(' 本列为本项目去分子重训。' if variant=='Zero' and ours else ''),pub['sources']['bai_folds'])
    for model,r in pub['bai_mean_baselines'].items():
        add(0,model,'L1000 整药五折','变化量 PCC ↑',r['pcc_deg_mean']['mean'],local(0,4),'公开折表',
            '训练集全局均值' if model=='Mean (all)' else '训练集同细胞系均值，无对应细胞则全局均值。',pub['sources']['bai_figure4a'])
    for k,r in pub['undetect'].items():
        if k in ('bai_xpert','bai_mlp'):
            continue
        add(0,r['method'],'L1000 整药五折','变化量 PCC ↑',r['pcc_deg_mean']['mean'],local(0,4),'论文原报',
            r['inputs']+'；板内 PCC '+fmt(r['pcc_within_mean']['mean'])+'。',pub['sources']['undetect_paper'])
    for r in ref['perturbation_prediction']:
        if 'UnDetect' not in r['method']:
            add(0,r['method'],'sci-Plex 3 · 外部协议',r['metric'],r['value'],None,'论文原报',r['setting']+' '+r['limitation'],r['source'])
    for a,u in rows(old[9],13,19):
        add(0,a[2],a[1],'变化量 PCC 或文中指标',a[3] if a[3]!='另见右列' else '见说明',None,'文献外参',a[6],u)
    for a,u in rows(old[10],5,11):
        add(0,a[0],'L1000 骨架五折','变化量 PCC ↑',a[1],None,'另一个划分',f'同表置零重训 {a[2]:.4f}。此处按骨架留出，不是本项目使用的整药五折。',u)
    for a,u in rows(old[2],5,17):
        add(1,a[1],a[0],'同机制 Top 50 ↑' if isinstance(a[3],float) else '原药找回诊断',
            a[3] if isinstance(a[3],float) else '见说明',None,'论文原报',
            (f'原药 Top 50：{fmt(a[2],True)}；目标相关：{fmt(a[4])}。' if a[2]!='另见右列' else '')+a[5],u,True)
    for a,u in rows(old[3],5,18):
        add(2,a[1],a[0],'合法率 ↑',a[2],None,'转引' if '转引' in a[1] else '文献外参',
            f'唯一率 {a[3]:.1%}；新颖率 {a[4]:.1%}；内多样性 {a[5]}；FCD {a[6]}。与 PDDGen 的 sci-Plex 留出不同。',u,True)
    for a,u in rows(old[4],5,16):
        add(2,a[1],'CURE 横评 · '+a[0],'PRnet 代理 MSE ↓',a[9],None,'文献外参',
            f'批内唯一 {a[3]:.2%}；FCD {a[5]}；完整结构与第二评分器见「生成原表」。',u)
    for a,u in rows(old[5],5,11):
        add(2,a[0],a[1],'原文指定指标',a[2],None,'文献外参',a[3]+' '+a[4],u)
    for c in range(3,11):
        name=old[6].cell(4,c).value
        values=[old[6].cell(i,c).value for i in range(5,15)]
        add(2,name,'SmilesGEN 遗传诊断','十个条件最高相似度的均值 ↑',statistics.mean(values),None,
            '公开表再汇总','按原表十个条件等权；每条件生成 50 次取最高 Tanimoto，不能解释为功能命中率。',links['SmilesGEN'])
    for a,u in rows(old[7],5,11):
        add(3,a[0],a[1],'原文指定指标',a[2],None,'文献外参',a[3],u)
    for a,u in rows(old[8],5,9):
        add(4 if a[0] in ('疾病新合成','分子后续验证','非无种子') else 5,a[1],a[0],
            '原文结果',a[2],None,'文献外参',a[3],u)
    for k,desc in [('complete','HuH-7 全库'),('unseen','HuH-7 去开发重合')]:
        s=hcc['screening'][k]
        for m,metric in [('hit_rate_at_k','前五阳性率 ↑'),('selectivity_spearman','选择性 Spearman ↑')]:
            add(3,'随机排序',desc,metric,s['random'][m],s['model'][m],'本次对照',
                f"全库基率 {s['positives']}/{s['n']}，只代表相对药敏。",rate='率' in metric,diff=True)
    for k,t in [('conditional_generation',2),('population_search',5)]:
        results=sci[k]['results']
        for mname,title in [('uniqueness','合法结构唯一率 ↑'),('novelty','训练外母体率 ↑'),('internal_diversity','内部多样性 ↑')]:
            def metric(arm,mname):
                return results[arm]['strata'][0]['metrics'][mname]['estimate']
            v,x=metric('reference',mname),metric('model',mname)
            add(t,'独立先验采样','sci-Plex 结构诊断',title,v,x,'本次对照','按骨架聚合；未达到覆盖门槛不报估计。',rate='率' in title,diff=x is not None and v is not None)
        if t==2:
            b=results['model']['strata'][0]['metrics']
            add(t,'同层错配目标','sci-Plex 结构诊断','合法率 ↑',b['permuted_validity']['estimate'],b['validity']['estimate'],
                '本次对照','等预算错配臂，比较结构，不是条件功能增量。',rate=True,diff=True)
    for model,score in [('ChEMBL 33 抽样','0 ± 0'),('Saturn','0 ± 0'),('GOLLuM-1x','0 ± 1'),('GOLLuM-10x','0 ± 0'),('SEGO','59 ± 10')]:
        add(5,model,'SEGO 表 3','理化达标骨架数 ↑',score,None,'文献外参',
            '100 次调用，阈值 0.7，10 个种子。仅为理化性质，保留原表舍入值。','https://arxiv.org/html/2607.12488')
    for name in ['LSTM-HC','LSTM-PPO','Reinvent','AugmentedHC','AugMemory','BestAgentReminder (BAR)',
                 'GraphGA','SmilesGA','Stoned','Mars','Mimosa','GFlowNet','GFlowNetDF','VS Random','VS MaxMin']:
        stated={'LSTM-HC':'600 秒第 1；1 万次评分第 3','AugMemory':'1 万次评分第 1','Reinvent':'600 秒第 3'}.get(name,'未摘录数值')
        add(5,name,'Diverse Hits 图 2','跨任务多样性平均排名 ↓',stated,None,'文献外参',
            '原文含 12 类生成方法（GFlowNet 两种配置）及 2 个虚筛对照。不是细胞响应实测；不从图形猜分。',
            'https://europepmc.org/article/PMC/PMC11323242')
    for name,url in [('ROBOT','https://arxiv.org/abs/2210.10953'),('Bayesian Illumination','https://doi.org/10.21468/scipostchem.4.1.001')]:
        add(5,name,'多解优化参考','同预算功能命中骨架数',None,None,'未同口径运行','多样性优化的邻近方法；无本项目同样本测量。',url)
    for t,names in enumerate([['训练库结构近邻'],['训练库表达余弦近邻','理化性质匹配随机库','原药准入诊断'],
                              ['无条件同解码器（不按目标重排）','低容量线性或 MLP 条件投影','目标方向反转'],
                              ['全谱反转','稳定模块逆转','应激校正逆转','匹配随机基因表','已知有效药模仿'],
                              ['稳定模块目标','应激校正目标','无条件同生成器'],
                              ['单种群无骨架档案','单种群有骨架档案','多种群无骨架档案','局部拉回度量性能消融']]):
        for name in names:
            add(t,name,'项目预设对照','本任务主指标',None,None,'尚无配对结果','未完成该对照的同协议比较。缺失不等于零。')
    # Keep neighboring work out of the head-to-head denominator, while making every
    # entry from the prior evidence inventory discoverable in a task or appendix.
    for i,task in [(8,2),(12,2),(16,4),(17,4),(20,4),(21,4),(22,2),(24,4),(30,5),(31,5),(32,5),(33,3),(35,3),(37,1)]:
        a=[c.value for c in evidence[i]]
        add(task,a[1],a[6],'历史证据摘录',a[8],None,'相邻工作',a[9],evidence.cell(i,12).hyperlink.target)
    add(4,'GPS / MolSearch','先导优化','无种子生成',None,None,'协议不同','依赖起始分子，不能充当本项目无种子生成基线成绩。',links['GPS'])
    add(2,'GexMolGen / Standard','无参考配体','条件功能增量',None,None,'未同口径运行','CURE 论文横评在本页另列；不混用 Screen 或 Retrieving 模式。',links['GexMolGen'])
    add(1,'GexMolGen / Retrieving','原生检索','独立方向余弦',None,None,'未同口径运行','不可将生成分子的结构恢复当作独立扰动检索。',links['GexMolGen'])
    add(3,'GPS / GPS4Drugs','固定库排序','本项目 HuH-7 选择性富集',None,None,'未同口径运行','原生 CTRP 和 PRISM 比较分行列出。',links['GPS'])
    overview=['整药五折 PCC 0.6222；板内 0.0338','前五余弦：L1000 0.0199；sci-Plex 0.0137',
              '合法率 9.989%；条件增量未判定','前五富集 2.325 倍；去重合后 0.771 倍',
              '合法率 3.125%；逆转功能未测','封闭库 0.5737 骨架/查询；开放生成未测']
    boundaries=['公开五折留整药；骨架折、不同输入和变体另列，不按跨协议数值排名。',
                '按候选实测余弦评价，不能换算成同机制或原药找回率。',
                '每条件 128 次，主臂 358/3,584 合法。未校准独立响应评分器。',
                '仅单个汇总签名，62 项中排除 35 个开发重合母体后重排 27 项。',
                '同一肝癌签名五种子 20/640 合法。没有独立模块或新分子实测。',
                '封闭库两臂各 9 次查表选 3 个，差值区间跨零。无新分子实测。']
    summaries=['公开 8 模型全部配置、两种均值、UnDetect 各版、WAVE、chemCPA、Cell-JEPA 等',
               'XPert、MLP、指纹岭回归、随机、RIGID 各版、近邻、条件 VAE、GeneSpeak-FP 等',
               'SmilesGEN、TransGEM、AET5、FAME、Gx2Mol、GexMolGen、CURE、DEG2MOL、GEMGen 等',
               'GPS、RGES / sRGES、OCTAD、TranSiGen、随机及预设疾病目标',
               'GEMGen、AET5、DRAGONET、GEM-GPT、PaccMannRL、先验采样等',
               '多种群与独立采样、SEGO 全表、Diverse Hits 方法、ROBOT、Bayesian Illumination 等']
    md=['# PDDGen 与全部基线同表比较','',
        '范围：项目登记竞品、历史基准清单、公开五折主表与消融、已运行内部对照。扩展方法单列；未跑不补零。**“—”表示未取得匹配数字，并非零分。**',
        '', '[Excel 完整工作簿](PDDGen_All_Baselines.xlsx) · [实验方法](../docs/conditional_metric_runs.md) · [已归档的六项实测](benchmark_results.md)','']
    for i,task in enumerate(tasks):
        ws=report.sheet(task,overview[i]+'。'+boundaries[i]+'  差值为我们减对照；只对已配对记录计算。',
                        ['对照方法 / 配置','范围','指标','对照成绩','PDDGen','差值','证据','比较条件','来源'],[28,26,27,29,15,16,20,52,11])
        md.extend(['## '+task,'',overview[i]+'。'+boundaries[i],'',
                   '| 方法或配置 | 数据与指标 | 对照 | PDDGen | 证据及条件 |','|---|---|---:|---:|---|'])
        for j,(method,scope,metric,value,ours,kind,explain,url,rate,diff) in enumerate(entries[i],3):
            report.write(ws,j,[method,scope,metric,value,ours,None,kind,explain,'来源' if url else ('本地' if value is not None else '未测')],own=(4,),
                         rates=(3,4) if rate else (),url=url,yellow=kind in ('尚无配对结果','未同口径运行','无法验收'))
            if diff:
                spec='+0.000%;-0.000%;0.000%' if rate else '+0.0000;-0.0000;0.0000'
                ws[0].write_formula(j,5,f'=E{j+1}-D{j+1}',report.style('#E6EFF5',True,spec),ours-value)
            model=f'[{method}]({url})' if url else method
            vals=[model,scope+' · '+metric,fmt(value,rate),fmt(ours,rate),kind+'：'+explain]
            md.append('| '+' | '.join(str(v).replace('|','／').replace('\n',' ') for v in vals)+' |')
        md.append('');report.end(ws,len(entries[i]))
        report.write(index,i+3,[task,overview[i],summaries[i],boundaries[i],'查看'],own=(1,),url=f"internal:'{task}'!A1")
        index[0].set_row(i+3,75)
    inventory=report.sheet('项目登记竞品','10 个源码竞品逐一对应本次结果。ScafVAE 只作为 DEG2MOL 依赖，不重复计作基线。原表转引不等于本地重训。',
                           ['登记方法','本次使用的外部证据','已知成绩','本项目同口径','对照说明','链接'],[26,39,36,27,65,12])
    representative=[('AET5 表 1','合法率 94.8%'),('原文表 2 / AET5 表 1','唯一率 84.9% / 50.3%'),
                    ('原文表 1','合法率 100%；新颖率 97.3%'),('TransGEM 表 3 转引','合法率 83.8%'),
                    ('原文表 1 · 未见骨架','PRnet MSE 0.4866'),('原文表 1 · 未见骨架','V×U×N 0.8040 ± 0.0194'),
                    ('CURE 表 1 · 未见骨架','PRnet MSE 5.0482'),('原文图 5D · 肝纤维化','优选合成物活性 8/17'),
                    ('原文图 3C · HepG2','药敏 AUROC 0.768'),('AET5 表 1 / CURE 表 1','合法率 74.1%；骨架留出 MSE 2.7208')]
    expected={p.stem for p in (ROOT/'baselines/manifests').glob('*.json')}-{'ScafVAE'}
    observed=set()
    for j,((a,u),(where,val)) in enumerate(zip(rows(old[1],5,14),representative,strict=True),3):
        name=a[0].replace('CURE / TBDD','CURE_TBDD');observed.add(name)
        assert any(name.split('_')[0] in row[0] for page in entries for row in page)
        report.write(inventory,j,[a[0],where,val,'未同口径重跑',a[3],'原文'],url=u)
    assert observed==expected and len(observed)==10
    report.end(inventory,10)
    extras=[('项目登记竞品','10 个源码竞品全覆盖','原生结果、转引与接入限制','ScafVAE 是依赖，不计为第 11 个独立模型。')]
    s=report.sheet('整药五折同列','完整、置零与置换均为重训，不是推理时遮挡。以发布主表为准；板内按匹配对照组另行中心化。',
                   ['方法','完整 PCC ↑','置零 PCC ↑','置换 PCC ↑','板内 PCC ↑','证据','备注','来源'],[32,17,17,17,17,24,65,12])
    report.write(s,3,['PDDGen',local(0,4),local(0,5),None,dpb['means']['full']['PCC_within'],'本次重训','置零列为去分子重训，未做置换重训。','本地'],green=True)
    j=4
    for method,groups in pub['bai'].items():
        vals=[groups[key]['pcc_deg_mean']['mean'] if key in groups else None for key in ('Full','Zero','Shuffle')]
        checked=method in ('XPert','MLP')
        if checked:
            assert abs(vals[0]-dpb['means'][method]['PCC_DEG'])<2e-6
        report.write(s,j,[method,*vals,dpb['means'][method]['PCC_within'] if checked else None,
                          '主表＋完整臂复算' if checked else '发布折表',pub['bai_inputs'][method],'折表'],url=pub['sources']['bai_folds']);j+=1
    for name,rv in pub['bai_mean_baselines'].items():
        report.write(s,j,[name,rv['pcc_deg_mean']['mean'],None,None,None,'发表图数据','训练折总体或按细胞系求均值。','原表'],url=pub['sources']['bai_figure4a']);j+=1
    for key,rv in pub['undetect'].items():
        if key not in ('bai_xpert','bai_mlp'):
            report.write(s,j,[rv['method'],rv['pcc_deg_mean']['mean'],None,None,rv['pcc_within_mean']['mean'],'论文原报',rv['inputs'],'原文'],url=pub['sources']['undetect_paper']);j+=1
    report.end(s,j-3)
    extras.append(('整药五折同列','完整、置零、置换、板内相关','PDDGen、8 个完整模型、2 种均值和 UnDetect 各变体','公开模型各自输入不同，不能解读成同资源排名。'))
    q=report.sheet('生成质量同列','同名指标放在同一列，不同数据与划分不排名。PDDGen 使用 sci-Plex；AET5 与 TransGEM 的数值按各自原表。',
                   ['方法','来源','合法率 ↑','唯一率 ↑','新颖率 ↑','内部多样性 ↑','FCD ↓','口径','证据'],[31,28,15,15,15,16,15,58,12])
    for j,(arm,prefix,name) in enumerate([('model','','PDDGen'),('model','permuted_','同层错配目标'),('reference','','独立先验采样')],3):
        v=sci['conditional_generation']['results'][arm]['strata'][0]['metrics']
        values=[v[prefix+k]['estimate'] for k in ['validity','uniqueness','novelty','internal_diversity']]
        report.write(q,j,[name,'sci-Plex 骨架留出',*values,None,'28 条查询，按骨架聚合；无 ChemNet 参考特征，不报告 FCD。','本地'],rates=(2,3,4),green=j==3)
    for j,(a,u) in enumerate(rows(old[3],5,18),6):
        report.write(q,j,[a[1],a[0],*a[2:8],'原表'],rates=(2,3,4),url=u)
    report.end(q,17)
    extras.append(('生成质量同列','17 行同列比较','AET5、TransGEM、FAME 等公开结果和本次生成结果','不同定义不算差距。'))
    for no,title,widths,hi in [(4,'生成原表',[15,22]+[13]*11+[13],16),(6,'遗传条件诊断',[15,12]+[16]*8+[12],14)]:
        s=old[no];sheet=report.sheet(title,s.cell(2,1).value,[c.value for c in s[4]],widths,2,'#436180')
        for j,(a,u) in enumerate(rows(s,5,hi),3):
            report.write(sheet,j,a,url=u)
        report.end(sheet,hi-4)
        extras.append((title,f'{hi-4} 行原表',s.cell(2,1).value,'同表内阅读，不混入新模型的实测排名。'))
    d=report.sheet('整药五折全部指标','8 个发布模型的 22 种配置 × 31 项指标；含全部 3,410 个原始折值。PDDGen 两臂另列实际核验的 PCC 和 RMSE。仅筛选同一指标阅读。',
                   ['方法','配置','指标','五折均值','折间 SD','折 0','折 1','折 2','折 3','折 4','输入条件','来源'],[23,19,31,15,15]+[13]*5+[54,13])
    j=3
    for arm,name in [('full','PDDGen'),('no_action','PDDGen 去分子')]:
        for key,metric in [('PCC_DEG','pcc_deg_mean'),('delta_RMSE','rmse_mean')]:
            vals=[f[arm][key] for f in primary['folds']]
            report.write(d,j,[name,'本次训练',metric,statistics.mean(vals),statistics.stdev(vals),*vals,'实际五折结果；不把其他未计算指标填为零。','本地'],green=True);j+=1
    for model,arms in pub['bai'].items():
        for variant,values in arms.items():
            for metric,v in values.items():
                assert len(v['folds'])==5 and math.isclose(statistics.mean(v['folds']),v['mean'],abs_tol=1e-9)
                report.write(d,j,[model,variant if model!='MLP' else 'Basal-only',metric,v['mean'],v['sd'],*v['folds'],pub['bai_inputs'][model],'折表'],url=pub['sources']['bai_folds']);j+=1
    assert j-7==682
    report.end(d,j-3);extras.append(('整药五折全部指标','22 种配置 × 31 项指标','所有 3,410 个公开折值；完整、置零重训、置换重训。','保留原模型的目标尺度与输入差异。'))
    e=report.sheet('扩展文献范围','原研究地图 40 项全部保留，包含背景、图谱与反证。它们不是 40 个已跑模型，也不都属于可参赛基线。',
                   ['工作','方向','任务与输入','已归档结果','比较边界','已读范围','来源'],[24,25,36,55,50,17,12],1,'#436180')
    for j,(a,u) in enumerate(rows(evidence,4,43),3):
        report.write(e,j,[a[1],a[2].split(' · ')[-1],a[6],a[8],a[9],a[10],'原文'],url=u)
    report.end(e,40);extras.append(('扩展文献范围','40 项历史研究','保留相邻模型、图谱及反证的覆盖边界。','范围索引，不作成绩排名。'))
    for i,vals in enumerate(extras,9):
        report.write(index,i,[*vals,'查看'],url=f"internal:'{vals[0]}'!A1")
    report.book.close()
    with note.open('x',encoding='utf-8') as handle:
        handle.write('\n'.join(md))
    print('rows per task:',dict(zip(tasks,map(len,entries))))
    print('scope:',len(observed),'manifest competitors, 682 publication metric rows, 40 contextual studies')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=REPORTS)
    build(parser.parse_args().out)
