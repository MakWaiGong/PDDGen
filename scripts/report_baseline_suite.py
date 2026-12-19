"""Publish the independently scored baseline suite without altering historical workbooks."""
import argparse
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from report_all_baselines import REPORTS, ROOT, RUNS, read, layout_height


OURS='PDDGen v1'
DPB=RUNS/'baseline_dpb_v1'
NAMES={'PDDGen':OURS,'NoDrug':'PDDGen · 去分子重训','StructureTransfer':'结构核残差迁移（适配）',
       'MeanAll':'训练集全局均值','MeanCell':'训练集同系均值'}
ORDER=['PDDGen','NoDrug','StructureTransfer','XPert','MLP','TranSiGen','DeepCE','MultiDCP','MeanAll','MeanCell',
       'CIGER','PRnet','PertDiT']
TASKS=['细胞扰动响应预测','表型引导的分子检索','表型条件分子生成','疾病逆转虚拟筛选','疾病逆转分子生成','多种群表型分子搜索']
SOURCE={'PDDGen':'冻结权重 · 既有预测重计','NoDrug':'冻结去分子臂 · 重计','StructureTransfer':'本次拟合 · 非原版 UnDetect',
        'XPert':'公开预测复算','MLP':'公开预测复算 · 仅对照表达','MeanAll':'本次按训练折计算','MeanCell':'本次按训练折计算',
        'CIGER':'公开预测 · 排序尺度','PRnet':'公开预测 · 归一化差值','PertDiT':'公开预测 · 归一化差值'}


def sha(p):return sha256(p.read_bytes()).hexdigest()


def outname(key):return NAMES.get(key,key)


def src(key):return SOURCE.get(key,'公开预测复算')


def ci(rec,key='ci95'):
    if not rec or rec.get(key) is None:return None
    bounds=rec[key]
    return f"[{bounds[0]:+.5f}, {bounds[1]:+.5f}]"


def get(d,keys):return [d.get(k) for k in keys.split()]


def load_source(task,ref,old):
    path=RUNS/'sciplex_v2/evaluation'/task/ref/'summary.json'
    assert sha(path)==old[path.relative_to(ROOT).as_posix()]
    arms=read(path)['results']
    return {k:v['strata'][0]['metrics'] for k,v in arms.items()}


class Book:
    def __init__(self,out):
        if not __debug__:raise RuntimeError('enable assertions for workbook validation')
        self.file=out/'PDDGen_Baseline_Reference.xlsx';self.md=self.file.with_suffix('.md')
        if self.file.exists() or self.md.exists():raise FileExistsError('use a new directory')
        out.mkdir(exist_ok=True,parents=True)
        self.old=REPORTS/'PDDGen_Methods_by_Metrics.xlsx'
        self.w=load_workbook(self.old);self.orig=list(self.w.worksheets)
        self.w.properties.title='PDDGen v1 / 离线基线实测与复算'
        self.w.properties.description='六项基准，区分已冻结预测、公开预测重计、适配重训、外部权重迁移及历史方法。'
        for s in self.orig:
            s.title='原档·'+s.title
            s.sheet_properties.tabColor='97A1AF';s.sheet_view.tabSelected=False
            s['A1']='历史快照（更新前）  /  '+s.title[3:]
        self.pages=[];self.values=[]
        self.text=['# PDDGen v1｜离线基线实测与复算','',
                   '绿色或粗体是冻结的 PDDGen，不表示最优。↑ 越大越好，↓ 越小越好。— 表示不适用、不可比或没有独立测量。',
                   '不同数据集、预训练、输入和计分口径分开解读。区间在固定划分内配对重抽，不含重新训练或换划分的不确定性。',
                   '','[工作簿与历史方法](PDDGen_Baseline_Reference.xlsx) · [逐折核验](baseline_suite_v1_audit.json) · [配对诊断](baseline_suite_v1_contrasts.json) · [复现说明](../docs/baseline_suite_v1.md)','']

    def page(self,name,note,cols,data,*,pct=(),ints=(),textcols=(),md=True,warn=(),precision=5):
        headers=['方法',*cols,'证据与限制']; n=len(headers)
        assert len({r[0] for r in data})==len(data) and len(set(headers))==n and all(len(r)==n for r in data),name
        s=self.w.create_sheet(name,len(self.pages));self.pages.append(name)
        s.sheet_view.showGridLines=False;s.sheet_view.zoomScale=85 if n<14 else 72;s.freeze_panes='B4'
        s.sheet_properties.tabColor='03796E' if name in TASKS else '315B7E'
        widths=[32]+[29 if i in textcols else max(14,min(24,len(label)+6)) for i,label in enumerate(cols,1)]+[43]
        if name=='外部模型 · 接入范围':widths=[24,23,67,68]
        for i,width in enumerate(widths,1):s.column_dimensions[get_column_letter(i)].width=width
        s.print_title_rows='1:3';s.print_title_cols='A:A';s.sheet_properties.pageSetUpPr.fitToPage=True
        s.page_setup.orientation='landscape';s.page_setup.paperSize=s.PAPERSIZE_A3
        s.page_setup.fitToWidth=1 if n<=14 else 3;s.page_setup.fitToHeight=0
        for j,value in enumerate(['PDDGen    /    '+name,note],1):
            s.merge_cells(start_row=j,start_column=1,end_row=j,end_column=n)
            cell=s.cell(j,1,value);cell.font=Font(name='Microsoft YaHei',size=15 if j==1 else 10,bold=j==1,color='FFFFFF' if j==1 else '13324A')
            cell.fill=PatternFill('solid',fgColor='132F49' if j==1 else 'E3F2F0')
            cell.alignment=Alignment(vertical='center',wrap_text=True,indent=1)
            s.row_dimensions[j].height=37 if j==1 else 52
        for c,label in enumerate(headers,1):
            cell=s.cell(3,c,label);cell.font=Font(name='Microsoft YaHei',size=10,bold=True,color='FFFFFF')
            cell.fill=PatternFill('solid',fgColor='00695C' if name in TASKS else '285674')
            cell.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
        s.row_dimensions[3].height=49;s.auto_filter.ref=f'A3:{get_column_letter(n)}{3+len(data)}'
        if md:self.text+=['## '+name,'',note,'','| '+' | '.join(headers)+' |','|---|'+'---|'*len(cols)+'---|']
        for r,row in enumerate(data,4):
            own=row[0]==OURS;line=[];bg='D6F2E8' if own else ('F0F5FA' if r%2 else 'FFFFFF')
            s.row_dimensions[r].height=max(34,layout_height([row[i] for i in [0,*textcols,n-1]],[widths[i] for i in [0,*textcols,n-1]]))
            for c,x in enumerate(row):
                if x is None:x='—'
                numeric=isinstance(x,(int,float));marked=(r-4,c) in warn
                cell=s.cell(r,c+1,x);cell.fill=PatternFill('solid',fgColor='FFEBCD' if marked else bg)
                cell.font=Font(name='Microsoft YaHei',size=10,color='9B4C06' if marked else '13324A',bold=own or c==0)
                cell.alignment=Alignment(horizontal='left' if c in (0,n-1) else 'center',vertical='center',wrap_text=True,indent=1 if c in (0,n-1) else 0)
                if numeric:
                    assert math.isfinite(x)
                    cell.number_format='0.000%' if c in pct else '#,##0' if c in ints else '0.'+'0'*precision
                    val=format(x,'.3%' if c in pct else ',.0f' if c in ints else f'.{precision}f')
                else:val=str(x).replace('|','／').replace('\n',' ')
                self.values.append((name,r,c+1,x))
                line.append('**'+val+'**' if own and c==0 else val)
            if md:self.text.append('| '+' | '.join(line)+' |')
        if md:self.text.append('')

    def finish(self):
        self.w.active=0
        self.w.save(self.file);self.md.write_text('\n'.join(self.text),encoding='utf8')
        copy=load_workbook(self.file,data_only=True)
        assert copy.sheetnames[:6]==TASKS and len(copy.worksheets)==len(self.pages)+24
        assert sum(c.comment is not None for c in copy['原档·全部方法索引']['A'])==123
        for name,r,c,x in self.values:
            y=copy[name].cell(r,c).value
            assert y==x or isinstance(x,(int,float)) and math.isclose(y,x,abs_tol=1e-12),(name,r,c)
        for title in self.pages:assert copy[title].freeze_panes=='B4'
        old=load_workbook(self.old)
        for sheet in old:
            current=copy['原档·'+sheet.title]
            for row in sheet:
                for cell in row:
                    if cell.coordinate=='A1' or cell.value is None:continue
                    test=current[cell.coordinate]
                    assert cell.value==test.value or (cell.data_type=='n' and math.isclose(cell.value,test.value,abs_tol=1e-12)),(sheet.title,cell.coordinate)
                    if cell.comment:assert test.comment.text==cell.comment.text
                    if cell.hyperlink:assert test.hyperlink.target==cell.hyperlink.target
        print('verified new sheets:',len(self.pages),'historical:',len(self.orig),'new cells:',len(self.values))


def build(out):
    audit_file=REPORTS/'baseline_suite_v1_audit.json'
    contrast_file=REPORTS/'baseline_suite_v1_contrasts.json'
    assert sha(audit_file)=='03889102061679cdcb85c29416ea9b851610753303cae05b8a58298a72690157'
    assert sha(contrast_file)=='d4b7e61d8fbd956745018f96092c7865a9002882abefa25b62703fa872d4f001'
    audit=read(audit_file);contrasts=read(contrast_file)
    assert contrasts['source_audit']==sha(audit_file) and audit['v1']==sha(REPORTS/'run_index.json')
    def protected(path):
        assert sha(path)==audit['sha256'][path.relative_to(ROOT).as_posix()],path
        return read(path)
    d={n:protected(DPB/n/'summary.json') for n in ORDER}
    runs={k:protected(RUNS/('baseline_'+k+'_v1')/'summary.json') for k in audit['summaries']}
    old=read(REPORTS/'run_index.json')['sha256']
    for file in ['reports/dpb_sources.json','runs/hcc_external_v1/summary.json']:
        assert sha(ROOT/file)==old[file]
    published=read(REPORTS/'dpb_sources.json');case=read(RUNS/'hcc_external_v1/summary.json')
    search=runs['search'];catalog=runs['catalog'];retr=runs['dpb_retrieval']['methods'];book=Book(out)
    gap=contrasts['paired']['StructureTransfer']['PCC_DEG']
    assert min(gap['folds'])>0
    book.text+=['## 先看结论','',
        f"- **整体响应与分子差异要分开看。** 去掉分子后，PDDGen 的五折变化 PCC 从 {d['PDDGen']['diagnostic']['PCC_DEG']['mean']:.5f} 升至 {d['NoDrug']['diagnostic']['PCC_DEG']['mean']:.5f}，但同对照块内的分子差异相关为零。",
        f"- **结构核残差提供了可检验的增量。** 相对同一去分子背景，五折都提高，平均变化 PCC 差 {gap['estimate']:+.5f}，配对 95% 区间 {ci(gap)}。这是事后诊断，不是原版 UnDetect 的成绩。",
        '- **检索与搜索分开报告。** 以固定排序规则和实测响应为准，不从多种排序中挑选最佳；封闭库的命中不外推至开放搜索。',
        '- **两个生成任务只有结构对照。** 合法率以所有尝试为分母，条件增量和独立功能表现未得到验证。','']
    rows=[]
    for n in ORDER:
        v=d[n];diag=v['diagnostic'];native=v['native'];extra=v['pddgen_minus_reference'].get('PCC_DEG') if n!='PDDGen' else None
        rows.append([outname(n),native['pcc_deg_mean']['mean'],native['pcc_deg_mean']['sd'],
                     native['spearman_deg_mean']['mean'],diag.get('PCC_within',{}).get('mean'),diag.get('RMSE',{}).get('mean'),
                     extra and extra['estimate'],ci(extra),src(n)])
    book.page(TASKS[0],'L1000 · 78,453 对，共 8,276 个药物 ID，整药五折等权。差值为 PDDGen 减该行。最后三行仅报各自原尺度相关，不跨尺度比较。块内指相同对照表达分组后去均值。',
              ['变化 PCC ↑','折间 SD','Spearman ↑','块内 PCC ↑','RMSE ↓','PCC 差','差值 95% 区间'],rows,textcols=(7,))
    rows=[]
    for n in ORDER:
        e=retr.get(n+'__mse');rank=retr.get(n+'__rank_ks');cos=retr.get(n+'__cosine')
        base=d[n]['diagnostic'].get('auxiliary_cosine5',{}).get('mean')
        context=src(n)
        if n in ('NoDrug','MLP','MeanAll','MeanCell'):context+='；同库预测并列'
        if n in ('PRnet','PertDiT'):context+='，未混用原始目标'
        gap=e or d[n]['pddgen_minus_reference'].get('auxiliary_cosine5')
        rows.append([outname(n),base,cos and cos['cosine5'],rank and rank['cosine5'],e and e['cutoff_ties'],
                     rank and rank['cutoff_ties'],ci(gap) if n!='PDDGen' else None,context])
    rows.append(['固定哈希顺序',retr['hash_order']['cosine5'],None,None,None,None,ci(retr['hash_order']),'不依赖候选响应；不重排'])
    book.page(TASKS[1],'L1000 追加诊断 · 4,058 条查询，库内 10–49 项。前三列均为入选前五的实测响应余弦；只改变排序规则。KS 为 CMap 式排名对照，非原版 CLUE。区间针对原 MSE 排序。',
              ['MSE 排序 Cos@5 ↑','余弦排序 Cos@5 ↑','双向 KS 排序 Cos@5 ↑','MSE 截点并列数','KS 截点并列数','PDDGen − 该行 95% 区间'],rows,ints=(4,5),textcols=(6,))
    def grow(label,m,t,note):
        return [label,t['attempts'],t['valid'],t['unique'],*get(m,'validity valid_unique_yield uniqueness novelty internal_diversity top_k_fill selected_scaffolds'),t['score_calls'],None,note]
    gen_cols=['尝试数','合法数','去重后','合法率 ↑','去重产率 ↑','唯一率 ↑','新颖率 ↑','内部多样性 ↑','前五填充 ↑','入选骨架均值 ↑','累计评分数']
    fmt=dict(pct=(4,5,6,7,9),ints=(1,2,3,11))
    a=search['conditional_generation']['arms'];sm=runs['smilesgen']['model']
    rows=[grow(label,a[k]['metrics'],a[k]['total'],note) for k,label,note in [
        ('full',OURS,'冻结主臂 · 自带重排'),('prior','独立先验采样','同解码器 · 按目标重排'),('unconditional','无条件同解码器','同先验池，按首次有效顺序，不重排'),
        ('mismatch','同层错配目标','共享随机起点，只改提示'),('reverse','目标方向反转','共享随机起点，方向取反')]]
    linear_file=RUNS/'linear_generation_v1/summary.json'
    assert sha(linear_file)=='9b6cf06e230921d760a6086717669bc3cccdc669df7ec15e3fdd56672322ee26'
    linear=read(linear_file)
    assert linear['replay']['refit_exact'] and linear['replay']['replay_exact'] and linear['replay']['attempts']==7168
    assert linear['metrics']['conditional_gain']['estimate'] is None
    for role,prefix,label,note in [('true','','线性投影 → 冻结 VAE','共享联合训练解码器；仅 21/28 查询有合法输出'),
                                    ('mismatch','permuted_','线性投影 · 错配提示','同投影和随机流；23/28 查询有合法输出')]:
        m={k[len(prefix):]:v['estimate'] for k,v in linear['metrics'].items() if k.startswith(prefix)}
        t=linear['totals'][role]
        assert t['attempts']==3584 and t['score_calls']==0 and abs(m['top_k_fill']*140-t['selected'])<1e-8
        rows.append(grow(label,m,t,note))
    rows.append(grow('SmilesGEN · 适配重训',sm['metrics'],sm['main'],'上游双 VAE · 无重排；多样性仅 14/28 可算'))
    rows.append(grow('SmilesGEN · 错配提示',{k[9:]:v for k,v in sm['metrics'].items() if k.startswith('permuted_')},sm['permuted'],'同一组适配权重 · 配对错配提示'))
    book.page(TASKS[2],'sci-Plex · 28 查询 × 128 次。含失败，去重按查询。唯一率等按骨架汇总，覆盖低于 80% 时不报。相同尝试上限不等于相同评分调用。独立评价器未校准，不能判定功能增量。',gen_cols+['功能增量 ↑'],rows,**fmt)
    screens={}
    for k in ('hcc','hcc_fit','gps'):
        for part in ('complete','unseen'):
            screens.setdefault(part,{}).update(runs[k]['screening'][part])
    rows=[]
    for key,label,note in [('model',OURS,'冻结 v1 · 负 RMSE'),('random','随机排序','5 个种子均值'),('structure_centrality','结构中心性','固定全库分数，去重后重排'),
        ('reverse_pearson','逆转 Pearson','共享 PDDGen 响应 · 164 个符号'),('reverse_cosine','逆转余弦','共享 PDDGen 响应'),('reverse_spearman','逆转 Spearman','共享 PDDGen 响应'),
        ('bidirectional_ks','双向 KS','共享 PDDGen 响应 · 非 RGES 原版'),('random_gene_list','匹配随机基因表','共享响应 · 仅匹配数量、方向'),
        ('morgan_nn','Morgan 近邻','独立训练 · 全库前五截点并列'),('morgan_nn_ks','Morgan 近邻 + KS','独立训练 · 去重库可命中 1–2 个'),
        ('morgan_krr','Morgan 核岭','独立训练 · HuH-7 25 个训练母体'),('morgan_krr_ks','Morgan 核岭 + KS','复用核岭预测，换排序规则'),
        ('gps_masked_z','GPS4Drugs · 迁移','官方四系权重 · 61/164 共有 · 训练暴露未知'),('gps_masked_no_dropout','GPS · 关闭 dropout','敏感性诊断 · 非原模型默认行为'),
        ('gps_masked_continuous','GPS · 连续方向分','未离散化的辅助诊断 · 61 基因'),('gps_signature_z','GPS · 扩展签名','213 个符号，额外信息，不参加同输入比较')]:
        rows.append([label,*[x for group in ('complete','unseen') for x in get(screens[group][key],
                      'enrichment_at_k hit_rate_at_k sensitivity_auroc selectivity_spearman')],note])
    book.page(TASKS[3],'一份 HuH-7 回顾性案例。全库 62（16 阳性），剔除 v1 训练及验证母体后 27（7 阳性）；后者不是 GPS 外部训练排重。仅表示相对药敏，不代表疾病逆转。',
              [f'{group} {metric} ↑' for group in ('全库','去重') for metric in ('EF@5','Hit@5','AUROC','Spearman')],rows,pct=(2,6))
    rows=[]
    for key,label in [('full',OURS),('prior','独立先验采样')]:
        arm=case['generation'][key];t={x:sum(r['audit'][x] for r in arm['runs']) for x in ('attempts','valid','unique','score_calls')}
        rows.append(grow(label,arm['means'],t,'原冻结记录 · 含重排'))
    for arm,label,note in [(runs['hcc']['generation']['unconditional_order'],'无条件同生成器','同先验池，按首次有效顺序取前五'),
             (runs['smilesgen_hcc']['generation']['smilesgen'],'SmilesGEN · 符号适配','单独重训 · 164 位符号输入，无重排')]:
        rows.append(grow(label,arm['means'],arm['totals'],note))
    book.page(TASKS[4],'同一肝癌提示，5 种子 × 128 次。按种子去重，不是跨种子唯一数。SmilesGEN 使用 164 个符号训练，PDDGen 学习连续响应；只看结构表现，不支持药效或同预算优胜主张。',gen_cols+['未提示模块余弦 ↑'],rows,**fmt)
    z=search['closed'];rows=[]
    for k,label,note in [('islands',OURS,'原三种群 · 末选骨架优先'),('independent','独立随机抽样','同起点，不放回'),('single','单种群','共享单个最优中心'),
          ('single_no_scaffold','单种群 · 无末选骨架优先','与单种群共享 9 次轨迹'),('islands_no_scaffold','多种群 · 无末选骨架优先','与主臂共享 9 次轨迹'),
          ('vs_maxmin','VS MaxMin · 适配','结构最远优先 · 独立轨迹'),('tanimoto_gp_ucb','Tanimoto GP-UCB · 适配','结构核 · 独立轨迹')]:
        area=z if k in z['means'] else catalog; a=area['means'][k]; b=area['full_minus_control'].get(k,{})
        hit=b.get('measured_hit_scaffolds');cos=b.get('measured_cosine')
        rows.append([label,a['measured_hit_scaffolds'],a['measured_cosine'],hit and hit['estimate'],ci(hit),ci(cos),note])
    book.page(TASKS[5],'封闭库 · 4,058 查询，同前三个起点，查 9 选 3，共用冻结的折外预测，入选后才读取实测响应。区间为 PDDGen 减各对照，命中阈值为余弦 ≥ 0.10。开放生成另见附表。',
              ['命中骨架数 ↑','实测余弦 ↑','骨架数差','骨架差 95% 区间','余弦差 95% 区间'],rows,textcols=(4,5))
    for task,label,keys,cols,refs,percent in [
        ('perturbation_prediction','骨架留出 · 响应预测','delta_pcc delta_cosine delta_mse direction_agreement state_pcc state_mse',
          ['变化 PCC ↑','变化余弦 ↑','变化 MSE ↓','方向一致 ↑','状态 PCC ↑','状态 MSE ↓'],[('no_action','PDDGen · 去分子重训'),('ridge','指纹岭回归')],(4,)),
        ('phenotype_retrieval','骨架留出 · 分子检索','measured_cosine_at_k sign_agreement_at_k response_coverage_at_k top_k_fill',
          ['前五实测余弦 ↑','方向一致 ↑','实测覆盖 ↑','前五填充 ↑'],[('ridge','指纹岭回归'),('random','随机排序')],(2,3,4))]:
        v=runs['sci']['tasks'][task];methods=dict(v['methods'])
        if task=='phenotype_retrieval':methods.update(runs['alignment']['tasks'][task]['methods'])
        names={'structure_1nn':'训练库结构 1NN','structure_5nn':'训练库结构 5NN','context_mean':'训练集上下文均值','expression_bridge':'表达近邻 → 结构桥接',
               'property_random':'理化性质分层随机','structure_cosine':'结构近邻 → 响应余弦','inverse_ridge':'表达 → 指纹岭回归','shuffled_ridge':'表达 → 指纹 · 错配重训'}
        vals={k:g['estimate'] for k,g in load_source(task,refs[0][0],old)['model'].items()}
        r=[[OURS,*get(vals,keys),None,None,'冻结结果']]
        for ref,x in refs:
            z=load_source(task,ref,old);m={k:g['estimate'] for k,g in z['reference'].items()}
            g=z['model_minus_reference'][v['primary']]
            assert abs(vals[v['primary']]-m[v['primary']]-g['estimate'])<1e-12
            r.append([x,*get(m,keys),g['estimate'],ci(g,'interval'),'原开发对照'])
        for k,w in methods.items():
            g=w['pddgen_minus_reference'];r.append([names[k],*get({a:b['estimate'] for a,b in w['metrics'].items()},keys),g['estimate'],ci(g,'interval'),'本次训练侧拟合或对照 · 不读候选响应'])
        note=f"sci-Plex · {v['queries']} 查询，{v['groups']} 个骨架。差值取首个数值指标（PDDGen 减该行），按骨架配对；区间只反映所示开发样本。"
        if task=='phenotype_retrieval':
            z=runs['alignment']['tasks'][task]['aligned_minus_shuffled']
            note+=f"另作配对：表达 → 指纹的真配对减错配重训为 {z['estimate']:+.5f}，95% 区间 {ci(z,'interval')}。"
        book.page(label,note,cols+['主指标差','差值 95% 区间'],r,pct=percent,textcols=(len(cols)+2,))
    a=search['population_search']['arms']
    geo_file=RUNS/'geometry_control_v1/summary.json'
    assert sha(geo_file)=='0d0d233bf657cad8015a88404d44f0901eb38fb673df097718260aefba77d797'
    geo=read(geo_file);sw=geo['arms']['local_geometry'];bill=geo['billing']
    assert all(geo['arms']['full']['totals'][k]==v for k,v in a['full']['total'].items())
    assert geo['matched_starts']==28 and sw['totals']['measured']==0 and sw['functional_endpoint'] is None
    assert bill['jvp']+bill['decoded_scores']==bill['total']==sw['totals']['score_calls'] and bill['maximum']<=128
    rows=[grow(label,a[k]['metrics'],a[k]['total'],'只计结构，不以预测分替代实测') for k,label in [('full',OURS),('prior','独立先验采样'),('single','单种群 · 保留骨架规则'),('single_no_archive','单种群 · 无档案'),('islands_no_archive','多种群 · 无档案')]]
    rows.append(grow('多种群 · 开启局部几何',sw['metrics'],sw['totals'],f"含 {bill['jvp']} 次 JVP 与 {bill['decoded_scores']} 次解码后评分；共同起点，之后随机流不同"))
    book.page('开放搜索 · 结构诊断','28 查询 × 128 次，实际评分数不同。未获得独立测量，不能将命中记零。关闭骨架档案同时改变迁移和末选；单种群两组仅末选有差异。多样性可算覆盖不足 80% 时不报。',gen_cols+['实测命中骨架 ↑'],rows,**fmt)
    rows=[]
    for n in ORDER:
        if n not in contrasts['paired']:continue
        z=contrasts['paired'][n];p=z['PCC_DEG'];b=z['PCC_within'];c=z['auxiliary_cosine5']
        assert abs(p['estimate']-d[n]['diagnostic']['PCC_DEG']['mean']+d['NoDrug']['diagnostic']['PCC_DEG']['mean'])<1e-10
        rows.append([outname(n),*p['folds'],p['estimate'],ci(p),b['estimate'],ci(b),c['estimate'],ci(c),src(n)])
    book.page('整药 · 相对去分子模型','事后诊断，方向与主表不同：各行减冻结的去分子臂，正值为提高。逐折列是变化 PCC 差。95% 区间按折内药物配对重抽 2,000 次；不是多重检验校正或重训区间。',
              [*[f'折 {f} PCC 差' for f in range(5)],'PCC 差','PCC 差 95% 区间','块内 PCC 差','块内差 95% 区间','Cos@5 差','Cos@5 差 95% 区间'],rows,textcols=(7,9,11))
    cols=list(published['metric_dictionary']);native=published['metric_dictionary']
    marked={(i,j) for i,n in enumerate(ORDER) for j,k in enumerate(cols,1) if k in d[n]['discrepancy_keys']}
    book.page('整药 · 本次 31 指标','全输入或指定对照。橙色表示至少一折超出与发布表的核对容差，不能作排名依据。CIGER 为排名分，PRnet 和 PertDiT 为归一化输出，保留其数值只为核对发布表，不与原始变化量横比。',
              [native[k]['label']+(' ↑' if native[k]['higher_is_better'] else ' ↓') for k in cols],
              [[outname(n),*[d[n]['native'][k]['mean'] for k in cols],src(n)] for n in ORDER],warn=marked,precision=6,md=False)
    flagged=audit['dpb']['exceptions'];r=[]
    for n in ORDER:
        if n not in published['bai']:continue
        vv=[row for row in flagged if row['model']==n];cnt=Counter(row['key'] for row in vv)
        r.append([n,len(vv),sum(v for k,v in cnt.items() if k.startswith(('pos_','neg_'))),sum(v for k,v in cnt.items() if k.startswith('pcc_top')),
                  cnt['mmd_deg_mean'],published['bai'][n]['Full']['mmd_deg_mean']['mean'],d[n]['native']['mmd_deg_mean']['mean'],
                  max((row['abs_gap'] for row in vv if row['key']!='mmd_deg_mean'),default=0.),'∆PCC 五折均复核通过；其他差异不用于排名'])
    book.page('公开预测 · 偏差核对','每个模型 31 指标 × 5 折。PCC 绝对容差 2×10⁻⁶，次指标容差 2×10⁻⁶ × (1+|发布值|)。小差异可能涉及并列顺序；MMD 分歧原因未定。',
               ['偏差格数','P@K 格数','Top-K PCC 格数','MMD 格数','原报 MMD','复算 MMD','其余最大绝对差'],r,ints=(1,2,3,4),precision=8)
    inv=protected(RUNS/'baseline_assets_v1/inventory.json')['models']
    info=[['SmilesGEN','适配重训','已回放两组模型','未按原论文数据及拆分复现'],['GPS4Drugs','官方权重推理','四系检查点及配套特征已核取','细胞系和签名覆盖不同；训练暴露未核清'],
          ['UnDetect','改编参照','本项目结构核残差迁移','未复现原版四视图与交互模块']]
    for k,v in inv.items():
        if k!='GPS':info.append([k,'未同协议运行',v['asset_fact'],v['input_and_boundary']+' '+v['code_license']])
    book.page('外部模型 · 接入范围','“未同协议运行”不表示作者未公开。其余方法与文献数值保留在原档。历史表均是更新前快照，当前值以本次工作表为准。',
              ['当前状态','资源核验'],info,textcols=(2,),md=False)
    book.text+=['## 使用范围','',
      '原档 24 个工作表保留上版方法、未测项和论文来源；原档的缺失标记仅描述更新前状态。工作簿前部为本轮实际运行与复算，不把外部方法的历史成绩填成项目实测。',
      '适配重训不是原论文复现。结构诊断不能替代功能检验，未获得独立测量不等于零命中。',
      f"公开折表有 {audit['dpb']['flagged']} 个次指标格超出容差，逐项见核验回执。相关差异不能据此归因为作者错误。",'']
    book.finish()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=REPORTS)
    build(parser.parse_args().out)
