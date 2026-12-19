"""Render only wide tables: one method per row and one metric per column."""
import argparse
import math
import statistics
from pathlib import Path

from report_all_baselines import MAP, REPORTS, RUNS, Report, layout_height, openpyxl, read, rows


OURS = 'PDDGen（我们）'
NO_DRUG = 'PDDGen · 去分子重训'
PRIOR = '独立先验采样'
DEC, PCT, INT = '0.0000', '0.000%', '#,##0'
EMPTY = '—'


def metrics(task, arm='model', ref='prior', prefix=''):
    src = read(RUNS / 'sciplex_v2' / 'evaluation' / task / ref / 'summary.json')
    return {k[len(prefix):]: v['estimate'] for k, v in src['results'][arm]['strata'][0]['metrics'].items()
            if k.startswith(prefix)}


def values(d, keys):
    return [d.get(k) for k in keys.split()]


class Matrix:
    def __init__(self, directory):
        directory.mkdir(exist_ok=True, parents=True)
        self.xls = directory / 'PDDGen_Methods_by_Metrics.xlsx'
        self.note = self.xls.with_suffix('.md')
        if self.xls.exists() or self.note.exists():
            raise FileExistsError('Use a fresh destination; prior reports are immutable.')
        self.r = Report(self.xls)
        self.md = ['# PDDGen 与全部基线｜方法 × 指标', '',
                   '每张表一行一个方法或独立模型版本。↑ 越大越好，↓ 越小越好。— 为未测、未报告或不适用，0 为实际数值。',
                   '仅在数据、划分、评价和输入条件一致时比较。外部文献数据保留原有口径，不能替代项目实测。',
                   '', '[下载 Excel，查看折级数据与来源](PDDGen_Methods_by_Metrics.xlsx)', '']
        self.pages = {}
        self.records = []

    def add(self, name, desc, headers, data, *, pct=(), integers=(), supplement=False, fold_data=None):
        """Data: (label, values, source/setting, optional URL). Fold data by row and metric."""
        methods = [x[0] for x in data]
        assert len(methods) == len(set(methods)), (name, 'duplicate methods')
        assert len(headers) == len(set(headers)), (name, 'duplicate metrics')
        assert all(len(d[1]) == len(headers) for d in data), name
        self.pages[name] = methods
        colnames = ['方法', *headers, '数据与来源']
        widths = [33] + [max(14, min(21, max(len(x) for x in h.split('\n'))+6)) for h in headers] + [35]
        tab = '#3D5E7B' if supplement else '#00695C'
        s, _ = self.r.sheet(name, desc, colnames, widths, anchor=1, tab=tab)
        s.set_row(2, 49); s.set_row(1, 46); s.set_zoom(85)
        s.repeat_columns(0, 0)
        s.set_landscape();s.set_paper(8);s.fit_to_pages(1 if len(headers)<=13 else 3,0)
        # No title stretching across the entire 31-metric display.
        if len(headers)>13:
            s.set_zoom(73)
        def text(x):
            return str(x).replace('\n', ' ').replace('|', '／')
        if not fold_data:
            self.md.extend(['## '+name,'',desc,'','| '+' | '.join(map(text,colnames))+' |',
                            '|---|'+'---:|'*len(headers)+'---|'])
        for j, (label, vals, context, link) in enumerate(data, 3):
            own = label == OURS
            bg = '#D4F2E7' if own else ('#EDF3F8' if j%2 else '#FFFFFF')
            s.set_row(j, max(34,layout_height([label,context],[widths[0],widths[-1]])))
            s.write(j,0,label,self.r.style(bg,True))
            md = [text(label)]
            for c,val in enumerate(vals,1):
                form = PCT if c in pct else INT if c in integers else DEC
                if val is None or val in ('未列','不适用','—'):
                    s.write(j,c,EMPTY,self.r.style(bg,False,'General'));md.append(EMPTY)
                elif isinstance(val,(float,int)):
                    assert math.isfinite(val)
                    s.write_number(j,c,val,self.r.style(bg,own,form))
                    md.append(format(val,'.3%' if form==PCT else ',.0f' if form==INT else '.4f'))
                else:
                    s.write_string(j,c,str(val),self.r.style(bg,own,'General'));md.append(text(val))
                self.records.append((name,j+1,c+1,val))
            if link:
                s.write_url(j,len(headers)+1,link,self.r.style(bg,link=True),context)
            else:
                s.write(j,len(headers)+1,context,self.r.style(bg))
            if not fold_data:
                md.append(f'[{text(context)}]({link})' if link and link.startswith('https:') else text(context))
                self.md.append('| '+' | '.join(md)+' |')
        s.autofilter(2,0,2+len(data),len(headers)+1)
        self.md.append('')
        if fold_data:
            # Keep the averages compact. To the right, grouped columns per fold, same method rows.
            s.outline_settings(True,False,False,True)
            d = len(headers)+2
            for block in range(6):
                start = d + len(headers)*block
                suffix = '折间 SD' if block==0 else f'折 {block-1}'
                s.set_column(start,start+len(headers)-1,17,None,{'level':1,'hidden':True})
                header = self.r.book.add_format(dict(font_name='Microsoft YaHei',bg_color='#255371',font_color='white',
                                                  bold=True,text_wrap=True,align='center',valign='vcenter',font_size=9))
                s.write_row(2,start,[f'{suffix}\n{h}' for h in headers],header)
                for j,(method,*_) in enumerate(data,3):
                    bg = '#D4F2E7' if method==OURS else ('#EFF5F9' if j%2 else '#FFFFFF')
                    for k,series in enumerate(fold_data[method]):
                        val = None if series is None else series['sd'] if block==0 else series['folds'][block-1]
                        s.write(j,start+k,EMPTY if val is None else val,self.r.style(bg,False,'0.000000'))
                        self.records.append((name,j+1,start+k+1,val))
            s.set_column(d+6*len(headers),d+6*len(headers),3,None,{'collapsed':True})

    def finish(self):
        self.md += ['## 整药五折全部指标','','Excel 末尾的完整、置零、置换三页各有 31 个指标列。右侧展开分组即可查看折间标准差和逐折原值。','']
        self.r.book.close()
        self.note.write_text('\n'.join(self.md),encoding='utf-8')
        wb = openpyxl.load_workbook(self.xls,data_only=True)
        assert wb.sheetnames == list(self.pages)
        for name,methods in self.pages.items():
            ws=wb[name]
            assert ws.freeze_panes=='B4' and ws['A3'].value=='方法'
            assert [ws.cell(j,1).value for j in range(4,4+len(methods))]==methods
        for name,r,c,v in self.records:
            actual=wb[name].cell(r,c).value
            if isinstance(v,(float,int)):
                assert math.isclose(actual,v,abs_tol=1e-12), (name,r,c,v,actual)
            else:
                assert actual == (EMPTY if v in (None,'未列','不适用','—') else str(v)), (name,r,c)
        print('Verified:',len(self.pages),'sheets,',len(self.records),'metric cells')


def build(directory):
    previous=openpyxl.load_workbook(REPORTS/'PDDGen_All_Baselines.xlsx',data_only=True).worksheets
    old=openpyxl.load_workbook(next(MAP.glob('PDDGen*20261218.xlsx')),data_only=True).worksheets
    urls={a[1]:url for a,url in rows(old[12],5,30)}
    pub=read(REPORTS/'dpb_sources.json'); sources=pub['sources']
    base=RUNS/'drug_blind_v1'
    scored=read(base/'scored/summary.json'); replay=read(base/'matched_replay/summary.json')['means']
    catalog=read(base/'catalog_scored/summary.json')
    hcc=read(RUNS/'hcc_external_v1/summary.json')
    names=[s.title for s in previous[1:7]]
    book=Matrix(directory)
    def registered(t,k):
        return next(rows(previous[t],k,k))
    def retain(t,indices,fields):
        result=[]
        for i in indices:
            a,url=registered(t,i)
            result.append((a[0],[None]*fields,a[6] if a[6]!='相邻工作' else '相邻工作 · 无同协议结果',url))
        return result
    def exp(key):
        return scored[key]['PCC_DEG']['mean']
    # Explicitly separate input ablations from different tasks or biological panels.
    p1=[(OURS,[exp('full'),replay['full']['PCC_within'],replay['full']['RMSE'],exp('no_action'),None,
               scored['full']['PCC_DEG']['sd']],'本地实测 · 置零列为去分子重训','')]
    for model,arms in pub['bai'].items():
        have=model in replay
        p=arms['Full']['pcc_deg_mean']
        complete=replay[model]['PCC_DEG'] if have else p['mean']
        withheld=values({key:x['pcc_deg_mean']['mean'] for key,x in arms.items()},'Zero Shuffle')
        within=replay[model]['PCC_within'] if have else None
        rmse=replay[model]['RMSE'] if have else arms['Full']['rmse_mean']['mean']
        note='主表＋公开预测复算' if have else '公开五折表'
        if model in ('PertDiT','PRnet'):
            note='归一化对数差值；误差见原始指标页';rmse=None
        if model=='CIGER':
            note='排序输出，误差不作同尺度比较';rmse=None
        p1.append((model,[complete,within,rmse,*withheld,p['sd']],note,sources['bai_folds']))
    for label,result in pub['bai_mean_baselines'].items():
        p=result['pcc_deg_mean'];p1.append((label,[p['mean'],None,None,None,None,p['sd']],'发布图数据 · 训练折均值',sources['bai_figure4a']))
    for key,result in pub['undetect'].items():
        if key in ('bai_xpert','bai_mlp'):
            continue
        p1.append((result['method'],[result['pcc_deg_mean']['mean'],result['pcc_within_mean']['mean'],None,None,None,None],
                   '论文原报 · '+('集成，额外先验' if key=='ensemble' else '非本地重训'),sources['undetect_paper']))
    for label,vals,_,_ in p1:
        zero=pub['bai'].get(label,{}).get('Zero')
        rmse_zero=zero['rmse_mean']['mean'] if zero and vals[2] is not None else None
        vals.extend(values(replay['no_action'],'PCC_within RMSE') if label==OURS else [None,rmse_zero])
    book.add(names[0],'L1000 整药五折  |  78,453 对。绿色为我们；— 表示未测、未报告或不可比。置零、置换均为重训。细胞系与骨架留出不混入本表。',
             ['变化量\nPCC ↑','板内\nPCC ↑','变化量\nRMSE ↓','置零重训\nPCC ↑','置换重训\nPCC ↑','PCC\n折间 SD','置零重训\n板内 PCC ↑','置零重训\nRMSE ↓'],p1)
    # One aggregate row per method, grouping the two retrieval cohorts by headers.
    ret=[]
    for model,key,arm,ref in [(OURS,'full','model','ridge'),('XPert','XPert',None,None),('MLP','MLP',None,None),
                              (NO_DRUG,'no_action',None,None),('指纹岭回归',None,'reference','ridge'),('随机排序',None,'reference','random')]:
        data=metrics('phenotype_retrieval',arm,ref) if arm else {}
        extra=[replay[key]['auxiliary_cosine5'] if key else None]
        extra+=values(data,'measured_cosine_at_k sign_agreement_at_k response_coverage_at_k top_k_fill')
        ext=key in ('XPert','MLP')
        ret.append((model,extra,'公开预测重新排序' if ext else '本地留出实测',sources['bai_release'] if ext else ''))
    ret+=retain(2,[22,23,24,25,26],5)
    book.add(names[1],'L1000：4,058 个追加检索查询。sci-Plex：56 个独立查询。两组各自比较，不拼成一次实验。原药与机制找回另列在「检索文献」页。',
             ['L1000\n前五余弦 ↑','sci-Plex\n前五余弦 ↑','sci-Plex\n方向一致率 ↑','sci-Plex\n实测覆盖率 ↑','sci-Plex\n前五填充率 ↑'],ret,pct=(3,4,5))
    gen_keys='validity uniqueness novelty internal_diversity valid_unique_yield top_k_fill selected_scaffolds score_calls'
    gen_head=['合法率 ↑','唯一率 ↑','新颖率 ↑','内部多样性 ↑','合法去重\n产率 ↑','前五\n填充率 ↑','入选骨架数\n每查询 ↑','实际评分数\n每查询']
    gen=[]
    for model,arm,prefix in [(OURS,'model',''),('同层错配目标','model','permuted_'),(PRIOR,'reference','')]:
        m=metrics('conditional_generation',arm,'prior',prefix)
        gen.append((model,values(m,gen_keys)+[None,m.get('conditional_gain')],'sci-Plex · 28 个查询',''))
    for a,url in rows(old[3],5,18):
        gen.append((a[1],[*a[2:6],None,None,None,None,a[6],None],a[0]+' · 不同划分',url))
    for label,source in [('GexMolGen','CURE'),('TRIOMPHE','CURE'),('CURE','CURE'),('DEG2MOL','DEG2MOL'),
                         ('GEMGen','GEMGen'),('Tx2Mol','Tx2Mol')]:
        gen.append((label,[None]*10,'外部指标见生成附表',urls[source]))
    gen+=retain(3,[54,55,56,57,58,59],10)
    book.add(names[2],'每条件 128 次。前 3 行为本项目同预算结果。其余为各论文原表或待测方法，不跨划分排名。条件增量缺少经独立校准的评价器。',
             [*gen_head,'FCD ↓','条件增量 ↑'],gen,pct=(1,2,3,5,6))
    screening=[]
    for method,role in [(OURS,'model'),('随机排序','random')]:
        vals=[]
        for subgroup in ('complete','unseen'):
            vals += values(hcc['screening'][subgroup][role], 'enrichment_at_k hit_rate_at_k sensitivity_auroc selectivity_spearman')
        screening.append((method,vals,'HuH-7 汇总案例' if role=='model' else '5 个排序种子均值',''))
    for label,ref in [('GPS / GPS4Drugs','GPS'),('RGES','Chen'),('sRGES','Chen'),('连接分活力校正','Koudijs'),('oncoPredict','Liu · m5C'),('TranSiGen','TranSiGen')]:
        screening.append((label,[None]*8,'未在本库重跑 · 见筛选文献',urls[ref]))
    screening+=retain(4,range(19,26),8)
    book.add(names[3],'HuH-7 相对药敏。全库 62 项；去除训练及验证中出现的母体后剩 27 项，重新取前五。文献中的其他细胞系和库单列，不代入本表。',
             [f'{grp}\n{x}' for grp in ['全库','剔除重叠后'] for x in ['前五富集 ↑','前五阳性率 ↑','AUROC ↑','Spearman ↑']],screening,pct=(2,6))
    disease=[]
    for method,arm in [(OURS,'full'),(PRIOR,'prior')]:
        result=hcc['generation'][arm];count=sum(v['audit']['valid'] for v in result['runs'])
        disease.append((method,[count,*values(result['means'],gen_keys),result['heldout_module_cosine']],'肝癌 · 5 种子 × 128 次',''))
    disease.extend([('GEMGen',[None]*10,'肝纤维化，非本任务；见疾病生成文献',urls['GEMGen']),
                    ('GPS / MolSearch',[None]*10,'需要起始结构，非无种子生成',urls['GPS'])])
    disease+=retain(5,range(11,19),10)
    book.add(names[4],'同一份肝癌签名，640 次尝试，产率和计数不能替代功能。没有独立的未提示模块、活力与应激测量。',
             ['合法数 ↑',*[x.replace('每查询','每种子') for x in gen_head],'未提示模块\n响应余弦 ↑'],disease,pct=(2,3,4,6,7),integers=(1,))
    search=[]
    for method,arm in [(OURS,'model'),(PRIOR,'reference')]:
        m=metrics('population_search',arm)
        closed=catalog['means'][0] if method==OURS else [None,None]
        search.append((method,values(m,'measured_hit_scaffolds measured_coverage validity uniqueness novelty internal_diversity valid_unique_yield top_k_fill selected_scaffolds')+
                       closed,'开放和封闭实验分别报告' if method==OURS else '开放生成对照',''))
    search.append(('独立抽样',[None]*9+catalog['means'][1],'封闭库对照',''))
    search+=retain(6,range(34,38),11)
    book.add(names[5],'开放：28 个查询，没有新分子的独立实测。封闭：4,058 个查询，同起点、查 9 选 3，方向命中阈值为余弦 ≥ 0.10。两种实验不能合并。',
             ['开放实测\n命中骨架 ↑','开放实测\n覆盖率 ↑','开放\n合法率 ↑','开放\n唯一率 ↑','开放\n新颖率 ↑','开放\n内部多样性 ↑','开放合法\n去重产率 ↑','开放\n前五填充率 ↑','开放\n入选骨架 ↑','封闭实测\n命中骨架 ↑','封闭实测\n响应余弦 ↑'],search,pct=(2,3,4,5,7,8))

    # Additional panels never insert an author's data into our measured cells.
    other=[]
    for model,arm,ref in [(OURS,'model','no_action'),(NO_DRUG,'reference','no_action'),('指纹岭回归','reference','ridge')]:
        m=metrics('perturbation_prediction',arm,ref)
        other.append((model,values(m,'delta_pcc delta_cosine delta_mse direction_agreement state_pcc state_mse'),'骨架留出 · 442 组',''))
    other.append(('训练库结构近邻',[None]*6,'未测',''))
    book.add('响应预测 · 骨架留出','sci-Plex 3 共有 977 个基因，按骨架宏平均。变化量与绝对状态分别报告。',
             ['变化量 PCC ↑','变化量余弦 ↑','变化量 MSE ↓','方向一致率 ↑','绝对状态 PCC ↑','绝对状态 MSE ↓'],other,pct=(4,),supplement=True)
    sk=[]
    for a,u in rows(old[10],5,11):
        sk.append((a[0],[*a[1:6],*a[6:9],*a[9:14]],'公开骨架五折',u))
    book.add('响应预测 · 公开骨架折','L1000 精确 BM 骨架留出，与原生整药留出和 sci-Plex 均不同。各列为变化量 PCC。',
             ['完整 ↑','置零 ↑','完整减置零']+[f'{arm}\n第 {i} 折' for arm in ('完整','置零') for i in range(1,6)],sk,supplement=True)
    rr=[]
    for a,u in rows(old[2],5,15):
        method=a[1]
        if a[0].startswith('去除测试药'):
            slot=0
        else:
            slot={'化合物留出':1,'BM 骨架留出':2,'外部实测留出':3}[a[0]]
        match=next((v for v in rr if v[0]==method),None)
        if match is None:
            match=(method,[None]*10,'RIGID 论文各表',u);rr.append(match)
        first=(0,2,5,7)[slot]
        vals=a[3:5] if slot in (0,2) else a[2:5]
        match[1][first:first+len(vals)]=vals
    book.add('检索文献','同机制与原药均为 Top-50。MCF7 原药已排除，其他场景有不同的分母，不是本次前五实测余弦。',
             ['MCF7\n同机制 ↑','MCF7\n目标相关 ↑','留药\n原药 ↑','留药\n同机制 ↑','留药\n目标相关 ↑','留骨架\n同机制 ↑','留骨架\n目标相关 ↑','外部\n原药 ↑','外部\n同机制 ↑','外部\n目标相关 ↑'],
             rr,pct=(1,3,4,6,8,9),supplement=True)
    book.add('原药诊断','已知原药准入；HT29 和 Tahoe 来自不同工作。',
             ['MRR ↑','原药 Hit@10 ↑','原药 Hit@100 ↑','靶点 Recall@10 ↑'],
             [('Finlayson · 对齐模型',[.042,.085,.432,None],'HT29 · 2,317 样本',urls['Finlayson']),
              ('GeneSpeak-FP',[None,.342,None,.409],'Tahoe · 38,400 查询',urls['GeneSpeak-FP'])],pct=(2,3,4),supplement=True)
    for start in (5,9,13):
        group=[]
        for a,u in rows(old[4],start,start+3):
            group.append((a[1],a[2:13],'CURE '+a[-1],u))
        book.add('生成横评 · '+old[4].cell(start,1).value,'CURE 论文使用 L3 配对表达；覆盖为重原子类型覆盖，PRnet 和 chemCPA 均为代理评价。',
                 [c.value for c in old[4][4]][2:13],group,pct=(1,2,10,11),supplement=True)
    genetic=[]
    for c in range(3,11):
        vec=[old[6].cell(i,c).value for i in range(5,15)]
        genetic.append((old[6].cell(4,c).value,[statistics.mean(vec),*vec],'SmilesGEN 表 1',urls['SmilesGEN']))
    book.add('遗传条件生成','每方法每条件生成 50 个分子，取相对已知配体的最高 Tanimoto。这里转为每个方法一行，基因条件分别占列。',
             ['平均值 ↑']+[f'{a[0]}\n{a[1]} ↑' for a,_ in rows(old[6],5,14)],genetic,supplement=True)
    book.add('生成文献 · 结构','各条件占独立列。V×U×N 为合法、唯一、新颖三项乘积。保持原文统计量，禁止跨数据集拼接。',
             ['随机谱\nV×U×N ↑','留骨架\nV×U×N ↑','留骨架\nECFP6 ↑','留骨架\nMACCS ↑','留骨架\nFraggle ↑','LINCS\n参考物找回 ↑','Tahoe\n参考物找回 ↑','不同骨架数 ↑','最高相似度\n相对提升 ↑'],
             [('DEG2MOL',[.7699,.8040,.2214,.6806,.6291,None,None,None,None],'10,280 基因＋GO · 5 种子均值',urls['DEG2MOL']),
              ('GEMGen',[None]*5+[203/404,242/640,None,None],'相似阈值 0.6 · 不含机制类似物',urls['GEMGen']),
              ('AET5',[None]*7+[960,None],'生成集整体',urls['AET5']),('Tx2Mol',[None]*8+[.241],'遗传扰动；非绝对相似度',urls['Tx2Mol'])],
             pct=(6,7,9),integers=(8,),supplement=True)
    book.add('筛选文献','不同疾病、细胞系和化合物库分列。GPS 的 40% 是作者所述 top hit rate，并非本项目 Top-5 阳性率。',
             ['HepG2\nAUROC ↑','文中 top\nhit rate ↑','肝癌选测\n三系均有效 ↑','与 IC₅₀\nSpearman','与 AUC\nSpearman','活力校正后\nSpearman','YAPC 前五十\n逆转命中 ↑','YAPC 前五十\n模仿命中 ↑'],
             [('GPS · Z-RGES',[.768,.40,6/18,None,None,None,None,None],'CTRP 393 项；另有 18 个选测',urls['GPS']),
              ('GPS · raw RGES',[.463]+[None]*7,'CTRP 393 项',urls['GPS']),('GPS · PRISM',[None]*8,'不同库，未给精确值',urls['GPS']),
              ('Chen · RGES',[None]*3+[.58]+[None]*4,'HepG2 24 药',urls['Chen']),('Chen · sRGES',[None]*4+[.43,None,None,None],'CTRPv2 192 药',urls['Chen']),
              ('Koudijs · 连接分',[None]*4+[.26,.04,None,None],'LIHC × PRISM 21Q2',urls['Koudijs']),
              ('TranSiGen',[None]*6+[.38,.80],'胰腺癌，模仿含额外先验',urls['TranSiGen'])],pct=(2,3,7,8),supplement=True)
    book.add('疾病生成文献','独立于本项目的肝纤维化选测案例；后续验证为选择后子集。',
             ['新合成数','出现细胞活性数','活性比例','转录验证数','小鼠证据分子数'],
             [('GEMGen',[17,8,8/17,2,1],'肝纤维化 · 优选后',urls['GEMGen']),('GPS / MolSearch',[None]*5,'带种子先导优化',urls['GPS'])],integers=(1,2,4,5),pct=(3,),supplement=True)
    litsearch=[]
    for a,url in rows(previous[6],12,33):
        name=a[0]
        raw=[float(i.strip()) for i in a[3].split('±')] if a[1]=='SEGO 表 3' else [None,None]
        rank={'AugMemory':1,'LSTM-HC':3}.get(name); fast={'LSTM-HC':1,'Reinvent':3}.get(name)
        litsearch.append((name,[*raw,rank,fast,None,None],a[1]+' · '+('未摘录数值' if not any(x is not None for x in (*raw,rank,fast)) else '原报'),url))
    litsearch.append(('CURE',[None]*4+[.636,.7264],'随机 bulk，非表型达标骨架',urls['CURE']))
    litsearch+=retain(6,[38,39,40],6)
    book.add('搜索文献','SEGO：100 次理化评分，10 个种子，阈值 0.7。Diverse Hits：两种预算下的平均名次。未摘录的图形数值不补零。',
             ['理化达标\n骨架均值 ↑','理化达标\n种子间 SD','1 万次评分\n排名 ↓','600 秒\n排名 ↓','独特骨架比 ↑','骨架新颖率 ↑'],
             litsearch,pct=(5,6),integers=(1,2,3,4),supplement=True)
    # Supplemental paper-specific measures kept away from the model's held-out test scores.
    ridge_a,link=registered(1,46);ridge_b,_=registered(1,47)
    ridge=[float(x) for row in (ridge_a,ridge_b) for x in row[3].split('±')]
    book.add('响应预测 · sci-Plex 文献','chemCPA 为 9 药留出，报告处理后表达 R²。岭回归为 2,000 基因、30 个划分种子，报告变化量 PCC。两者不能直接排名。',
             ['977 基因\n平均 R² ↑','977 面板\n50 差异基因 R² ↑','2000 基因\n平均 R² ↑','2000 面板\n50 差异基因 R² ↑','留骨架\n变化 PCC ↑','留骨架\n划分间 SD','留骨架和细胞\n变化 PCC ↑','留骨架和细胞\n划分间 SD'],
             [('chemCPA · 预训练',[.68,.54,.69,.47]+[None]*4,'两套独立配置',registered(1,43)[1]),
              ('chemCPA · 无预训练',[.51,.32]+[None]*6,'共有基因面板',registered(1,44)[1]),
              ('细胞系、剂量与分子指纹岭回归',[None]*4+ridge,'两个协议分别统计',link)],supplement=True)
    book.add('响应预测 · 文献','多个数据源分列：同一方法只出现一次。绝对表达 PCC、变化量 PCC 与 L5 逐系宏平均相关不能互换。',
             ['L3 原文\n预测 PCC ↑','L3 留药\n变化 PCC ↑','L3 留细胞\n变化 PCC ↑','一期 L5\n按母体 ↑','一期 L5\n按板 ↑','二期 L5\n按母体 ↑','二期 L5\n按板 ↑','Norman\n变化 PCC ↑','Adamson\n变化 PCC ↑','Norman\n状态 PCC ↑','Adamson\n状态 PCC ↑'],
             [('TranSiGen',[registered(1,50)[0][3]]+[None]*10,'LINCS2020 · 预测，不是重构',urls['TranSiGen']),
              ('WAVE',[None,'约 0.57','约 0.29']+[None]*8,'L3 两种留出分别测试',urls['WAVE']),
              ('UnDetect',[None]*3+[.345,.287,.462,.407]+[None]*4,'两期独立报告',urls['UnDetect']),
              ('逐系结构核',[None]*3+[.332,.273,.362,.342]+[None]*4,'UnDetect 表 3',urls['UnDetect']),
              ('Cell-JEPA',[None]*7+[.059,.120,.787,.937],'遗传扰动',urls['Cell-JEPA']),('scGPT',[None]*7+[.103,.173,.631,.905],'遗传扰动',urls['Cell-JEPA'])],supplement=True)
    # Preserve all long-form information as cell comments in a de-duplicated method index.
    aliases={'仅对照 MLP':'MLP','去分子重训':NO_DRUG,'同层错配对照':'同层错配目标','FAME · 转引':'FAME',
             'GexMolGen / Standard':'GexMolGen','TranSiGen 原文':'TranSiGen','GPS / MolSearch':'GPS'}
    methods={}
    for t,s in enumerate(previous[1:7]):
        for a,u in rows(s,4,s.max_row-2):
            method=a[0].split(' · 置')[0].split(' 图 ')[0].split(' 表 ')[0]
            method=aliases.get(method,method)
            item=methods.setdefault(method,[[],set(),None]);item[1].add(t)
            item[0].append(' | '.join(str(x) for x in a[:8]))
            if u: item[2]=u
    assert sum(len(x[0]) for x in methods.values())==215
    check_rows=[(OURS,['实测','实测','结构','案例','结构','诊断'],'每行一个方法；详见各页','')]
    for k,(comments,which,u) in methods.items():
        check_rows.append((k,['收录' if i in which else None for i in range(6)],'查看原记录批注',u))
    book.add('全部方法索引','仅为覆盖索引，收录不代表已重训。鼠标悬停方法名可查看该方法在上版中的所有记录与限制。',
             ['响应预测','分子检索','表型生成','疾病筛选','疾病生成','多种群搜索'],check_rows,supplement=True)
    ix=book.r.book.get_worksheet_by_name('全部方法索引')
    for i,(comments,_,_) in enumerate(methods.values(),4):
        ix.write_comment(i,0,'\n\n'.join(comments),{'width':535,'height':min(730,90*len(comments)+50),'author':'PDDGen'})
    keys=list(pub['metric_dictionary'])
    titles=[x['label']+(' ↑' if x['higher_is_better'] else ' ↓') for x in pub['metric_dictionary'].values()]
    count=0
    for tag,tab in [('Full','完整输入'),('Zero','置零重训'),('Shuffle','置换重训')]:
        series={};data=[]
        def write_series(method,stats,origin,url):
            series[method]=[stats.get(k) for k in keys]
            data.append((method,[x['mean'] if x else None for x in series[method]],origin,url))
        arm='full' if tag=='Full' else 'no_action'
        mine={}
        if tag!='Shuffle':
            for key,k in [('pcc_deg_mean','PCC_DEG'),('rmse_mean','delta_RMSE')]:
                mine[key]={**scored[arm][k],'folds':[fold[arm][k] for fold in scored['folds']]}
        write_series(OURS,mine,'未做置换' if not mine else '本次五折训练','')
        for method,variants in pub['bai'].items():
            if tag not in variants:continue
            v=variants[tag];count+=sum(len(e['folds']) for e in v.values())
            source='仅对照 · 不含药物' if method=='MLP' else ('原生归一化差值' if method in ('PRnet','PertDiT') else '发布折表')
            write_series(method,v,source,sources['bai_folds'])
        book.add('整药 31 指标 · '+tab,'可见列为五折均值。用左上角分组按钮展开右侧折间标准差与五折原值。PDDGen 仅填已有同口径结果。',titles,data,supplement=True,fold_data=series)
    assert count==3410
    book.finish()
    print('Checked all prior records: 215. Published fold values:',count)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=REPORTS)
    build(parser.parse_args().out)
