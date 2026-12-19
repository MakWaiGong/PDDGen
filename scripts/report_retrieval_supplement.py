"""Build a new workbook from the sealed parent; preserve all pre-existing data rows."""
import argparse
from pathlib import Path
import json
import math
from openpyxl import load_workbook
from openpyxl.styles import Alignment, PatternFill, Font
from openpyxl.comments import Comment
from openpyxl.worksheet.hyperlink import Hyperlink

from report_baseline_suite import ROOT, RUNS, REPORTS, Book, ORDER, TASKS, ci, outname, read, sha

OLD = REPORTS/'PDDGen_Baseline_Reference.xlsx'
RET = RUNS/'retrieval_supplement_v1'
DIAG = RUNS/'v1_output_diagnostics/summary.json'
PINS = {
    OLD: 'b3069151a34bf5483e95ebcaa8bff288eaa0047ff903bf7bb6388c803df49ec9',
    RET/'locked.json': '57b56ac1937b2f3b1be372812f4aaf81331405ff1e7d56541a8c6f98a9704709',
    RET/'summary.json': '75c86d283f86d26c4c28ca44efbd2ecaeab0622f7fa5cdb18a68c55ca57b80dc',
    DIAG: '8f986ba4a2fd036884676e7c3d7aedc70be60883a0404013be5437a9fa714870',
    RUNS/'baseline_dpb_retrieval_v1/summary.json': '940b9986b81f188bd8de9f6ee3b809376d9f37b2cd4b40ace98b94e9fb94af21',
}
PAPERS = [
    ['SmilesGEN','IJCAI 2025','已适配重训','双通道 VAE；本地骨架留出','上游网络，训练集重建词表，未复现原论文成绩。', 'https://doi.org/10.24963/ijcai.2025/1008'],
    ['FAME','SIAM SDM 2022','未同协议实测','表达谱引导的片段生成','需核清代码许可、预训练权重和邻居片段表是否包含测试结构。','https://doi.org/10.1137/1.9781611977172.81'],
    ['Gx2Mol','ECML PKDD 2025','未同协议实测','表达谱到小分子','固定快照未定位可核验权重和作者环境文件，代码许可待核；需对齐基因面板与划分。','https://doi.org/10.1007/978-3-032-06066-2_20'],
    ['TransGEM','Bioinformatics 2024','未同协议实测','疾病与正常表达差值','检查点有目录记录，原词表和许可未核清；978 维输入不能直接换成 977 维。','https://doi.org/10.1093/bioinformatics/btae189'],
    ['AET5','PLOS Computational Biology 2026','未同协议实测','转录组引导，含逆转任务','底座与两阶段模型资产未核齐，原抽样、过滤口径和划分需对齐。','https://doi.org/10.1371/journal.pcbi.1014703'],
    ['CURE','arXiv 2026','仅核实预印本','给定转录状态转换','本次未核实正式出版条目，未取得完整检查点；不据此断言未录用或未公开。','https://arxiv.org/abs/2605.15243'],
]


class Supplement(Book):
    def __init__(self, out):
        if not __debug__: raise RuntimeError('enable verification assertions')
        out=out.resolve()
        if not out.is_relative_to(ROOT):raise ValueError('output must stay inside project')
        out.mkdir(exist_ok=True,parents=True)
        self.file = out/'PDDGen_Baseline_Supplement.xlsx'
        self.md = self.file.with_suffix('.md')
        self.receipt = out/'retrieval_supplement_v1.json'
        if any(p.exists() for p in (self.file,self.md,self.receipt)):raise FileExistsError('use new paths')
        for path,digest in PINS.items():assert sha(path)==digest,path
        self.w=load_workbook(OLD); self.w.properties.title='PDDGen v1 / 检索补测与输出诊断'
        self.pages=list(self.w.sheetnames[:6]); self.values=[]
        self.text=['# PDDGen v1｜检索补测与输出诊断','',
                   '[补测工作簿](PDDGen_Baseline_Supplement.xlsx) · [原版实测](PDDGen_Baseline_Reference.md) · [补测回执](retrieval_supplement_v1.json)','',
                   '补测使用原来 4,058 条查询、原候选库和分折。所有排序均以入选前五个候选的原尺度实测响应平均余弦计分，五折等权，未重训模型。',
                   '排序决定先锁定，再读候选响应。区间按折内查询药物配对重抽 2,000 次，未作多重比较校正。补充分析不替换原 MSE 排序结果。','']

    def replace(self, s, row, column, value):
        c=s.cell(row,column);c.value=value
        if isinstance(value,(int,float)):
            c.number_format='#,##0' if column in (5,6) else '0.00000'
        else:
            c.alignment=Alignment(horizontal='left' if column==8 else 'center',vertical='center',wrap_text=True)
        self.values.append((s.title,row,column,value))

    def retrieval(self,r,base):
        s=self.w[TASKS[1]]
        # Keep the PDDGen row in sight below the frozen column headers on scroll.
        s.sheet_view.pane.ySplit=4.;s.sheet_view.pane.topLeftCell='B5'
        s['A2']='L1000 · 4,058 查询。三列均为前五实测余弦。原 MSE 的区间为 PDDGen 减该行。只按基因次序比较的行不报原幅度距离；PRnet 和 PertDiT 的配套查询另见“检索 · 归一化查询”。'
        s.row_dimensions[2].height=60;s.column_dimensions['H'].width=47
        for c in 'BCDEF':s.column_dimensions[c].width=max(19,s.column_dimensions[c].width)
        s['G4']='参照行'
        for row,name in enumerate(ORDER,4):
            assert s.cell(row,1).value==outname(name)
            if name in ('MeanAll','MeanCell'):
                assert math.isclose(s.cell(row,2).value,r[name+'__mse']['mean'],abs_tol=1e-12)
                self.replace(s,row,3,r[name+'__cosine']['mean'])
                self.replace(s,row,5,r[name+'__mse']['cutoff_ties'])
                self.replace(s,row,8,'三种排序全部并列；按固定哈希顺序取前五。')
            if name in ('PRnet','PertDiT','MeanAll','MeanCell'):
                self.replace(s,row,4,r[name+'__rank_ks']['mean'])
                self.replace(s,row,6,r[name+'__rank_ks']['cutoff_ties'])
            if name in ('PRnet','PertDiT','CIGER'):
                for column in (2,3,5,7):
                    self.replace(s,row,column,'不适用' if name=='CIGER' else ('见归一化表' if column!=7 else '原尺度不可比'))
                    cell=s.cell(row,column);cell.fill=PatternFill('solid',fgColor='FFF2DB')
                    if name!='CIGER' and column!=7:
                        cell.hyperlink=Hyperlink(ref=cell.coordinate,location=f"'检索 · 归一化查询'!A{row-11}",tooltip='查看配套查询的实测结果')
                        cell.font=Font(name='Microsoft YaHei',size=10,color='125E98',underline='single')
                self.replace(s,row,8, '基因排序分，不当作表达量。另见“检索 · 统一基因排序”。' if name=='CIGER' else
                             '此处只用原查询和候选基因次序；归一化查询与预测配对的三项另列。')
            if name+'__rank_ks' in base:
                assert math.isclose(s.cell(row,4).value,r[name+'__rank_ks']['mean'],abs_tol=1e-12)
        for col in (3,4,5,6):self.replace(s,17,col,'不适用')
        self.replace(s,17,8,'固定顺序参照；不是均匀随机抽样的期望。')
        s['D3'].comment=Comment('统一使用原始查询的上下调基因集。PRnet/PertDiT 只取各自预测内的基因顺序，归一化可改变次序。','PDDGen')
        s['B17'].comment=Comment('沿用主表参照位置，这一数值由固定哈希顺序取得，不是预测 MSE。','PDDGen')
        for i in range(12,18):s.row_dimensions[i].height=48
        gen=self.w[TASKS[2]]
        gen['A2']='sci-Plex · 28 查询 × 128 次。此页为实跑结果，适配的外部生成器仅 SmilesGEN；其余为内部对照。已发表候选与未测原因见“生成 · 发表与准入”。独立评价器未校准，功能增量缺测；可算覆盖不足 80% 不报。'
        gen.row_dimensions[2].height=57
        gen['A2'].hyperlink=Hyperlink(ref='A2',location="'生成 · 发表与准入'!A1",tooltip='查看其他已发表方法')
        gen['A2'].font=Font(name='Microsoft YaHei',size=10,color='13324A')
        self.text+=['## 原查询主表补了什么','',
                    '- 训练集全局均值和同系均值：三种规则均为 0.01773，4,058 条查询的第 5、6 位全部打平，实际是固定哈希顺序。',
                    '- CIGER 的输出是排序分，不拿去和表达差值做原幅度误差比较。新增统一的 Spearman 排序，保留原双向 KS。',
                    '- PRnet 和 PertDiT 的归一化表达差值不能直接与原始表达差值做 MSE 比较。采用两种分析：对齐各自的查询，或用原查询只看候选内基因次序。两种分析的 KS 不是同一个输入。',
                    '- 表中“参照行”没有对自身的比较区间；固定哈希顺序没有其他打分规则。原版第 4 行不是隐藏行，本副本在滚动时固定该行。','']
        u=r['expected_random']['mean'];gap=r['PDDGen__mse']['minus_expected_random']
        self.text+=[f"同一候选库均匀不放回取五个，其平均余弦的解析期望为 **{u:.5f}**。PDDGen 原 MSE 排序为 **{r['PDDGen__mse']['mean']:.5f}**，相对期望差 {gap['estimate']:+.5f}，95% 区间 {ci(gap)}。这不是另一个固定的随机种子，也不表示所有外部任务均有增益。",'']
        rows=[]
        for name in ('PRnet','PertDiT'):
            m,c,k=(r[name+'__native_'+x] for x in ('mse','cosine','rank_ks'))
            rows.append([name,m['mean'],c['mean'],k['mean'],m['cutoff_ties'],k['cutoff_ties'],ci(m['minus_expected_random']),
                         '同一批样本；归一化只用于查询与预测的匹配。'])
        self.page('检索 · 归一化查询','仅对 PRnet、PertDiT 使用其配套归一化查询。五折身份及两套查询文件逐折相同。计分仍是原尺度前五实测余弦，不同于原查询主表；区间为本行 MSE 排序减均匀随机期望。',
                  ['MSE 排序 Cos@5 ↑','余弦排序 Cos@5 ↑','双向 KS 排序 Cos@5 ↑','MSE 截点并列','KS 截点并列','相对随机 95% 区间'],rows,textcols=(6,),ints=(4,5))
        rows=[]
        for name in ORDER:
            k=r[name+'__rank_ks'];v=r[name+'__rho']
            ties=k['cutoff_ties'] if k['cutoff_ties'] is not None else base[name+'__rank_ks']['cutoff_ties']
            rows.append([outname(name),k['mean'],v['mean'],ties,v['cutoff_ties'],ci(k.get('minus_PDDGen__rank_ks')) or '参照行',
                         ci(v.get('minus_PDDGen__rho')) or '参照行',
                         '预测出自归一化空间；基因次序可能改变。' if name in ('PRnet','PertDiT') else '同库打平，由固定顺序决定。' if ties==4058 else '只比较基因顺序，不校准幅度。'])
        self.page('检索 · 统一基因排序','相同的原始查询；双向 KS 用两端各 100 个基因，Spearman 用全部 978 个基因的平均秩。终点都是原始实测 Cos@5。区间为该行减相同排序规则下的 PDDGen，与原主表差值方向不同。',
                  ['KS 排序 Cos@5 ↑','Spearman 排序 Cos@5 ↑','KS 截点并列','Spearman 截点并列','KS 差 95% 区间','Spearman 差 95% 区间'],rows,ints=(3,4),textcols=(5,6))

    def publications(self):
        note='前五项为已核实的正式出版实例，不是穷尽清单。只将实际按本地任务重训的 SmilesGEN 计入实测。点击方法名查看原文；文献成绩与本地离线评价分开。'
        self.page('生成 · 发表与准入',note,['出版渠道','本地状态','原任务或适配'],[p[:-1] for p in PAPERS],textcols=(1,2,3),md=False)
        s=self.w[self.pages[-1]];s.column_dimensions['E'].width=57
        self.text+=['## 生成模型：发表与实跑是两件事','',note,'','| 方法 | 出版渠道 | 本地状态 | 主要区别或限制 |','|---|---|---|---|']
        for i,(name,venue,status,scope,note,url) in enumerate(PAPERS,4):
            s.cell(i,1).hyperlink=url;s.cell(i,1).font=Font(name='Microsoft YaHei',size=10,color='125E98',bold=True,underline='single')
            s.row_dimensions[i].height=max(s.row_dimensions[i].height,53)
            self.text.append(f'| [{name}]({url}) | {venue} | {status} | {scope}。{note} |')
        self.text.append('')

    def diagnosis(self,d):
        means=d['response']['means'];rows=[]
        for name in ORDER:
            if name not in means:continue
            v=means[name];rows.append([outname(name),v['mse'],v['block_mean'],v['within'],v['within_gain'],
                '对照块内预测近常量。' if name in ('NoDrug','MLP') else '按测试行计算，再对五折等权平均。'])
        self.page('诊断 · 误差分解','全部 78,453 行，逐折按相同对照表达分组。总 MSE = 块均值误差 + 块内误差。块内改善率为 1 − 块内误差 / 观测块内变异，正数优于不预测块内差异。按行计权，区别于原块内 PCC。',
                  ['总 MSE ↓','块均值 MSE ↓','块内 MSE ↓','块内改善率 ↑'],rows,pct=(4,),precision=6)
        g=d['generation'];c=g['changes'];x=g['counts'];rows=[]
        for i,(key,label) in enumerate([('attempts','PDDGen v1'),('permuted_attempts','同层错配提示')]):
            v=x[key];valid=v['ok']+v['duplicate'];assert sum(v.values())==3584
            rows.append([label,3584,v['decode_failed'],v['invalid'],valid,v['duplicate'],v['ok'],g['top5_slot_counts'][i],valid/3584,'逐查询去重，含失败尝试。'])
        self.page('诊断 · 生成提示错配',f"28 对查询，初始 32 次相同。错配后，{c['changed_top5_set']}/28 的入选集合改变，{c['changed_ordered_list']}/28 的有序名单改变。两组各填充 124/140 个位置，按查询比较有 {g['top5_slot_counts'][2]} 个共同母体。改变输出不代表功能改善。",
                  ['尝试','解码失败','无效','合法','合法重复','去重后','入选','合法率 ↑'],rows,ints=tuple(range(1,8)),pct=(8,))
        self.text+=['## 解释与复核','',
                    '五个折里，完整模型的块均值误差和块内误差都比去分子重训臂大。前者也变差，不能将性能下降完全归给分子编码器。块是逐折按相同对照表达划分，不指实际物理孔板；单样本块的块内误差为零。',
                    '整药轨先预热并冻结字符 VAE，再训练响应头；与 sci-Plex 联合训练不同。生成时首轮来自共同先验，目标经预测误差影响后续搜索和选择，不是每一步解码都直接读取目标。以上是可检查的实现事实，不是单独模块的因果结论。',
                    '测试阶段只用已封存的数据。实验环境与原版相同。若要重放，在原环境中运行 `python -B tests/test_retrieval_supplement.py --verify-real`；用 `python -B tests/test_retrieval_supplement.py -v` 运行反例测试。',
                    '新运行在独立副本执行 `python -B scripts/retrieval_supplement.py predict` 后，另起进程运行 `python -B scripts/retrieval_supplement.py score --expected <前一步打印的摘要>`，再执行 `python -B scripts/v1_diagnostics.py`。报告和实跑核验绑定本次摘要，不接受未核准的新结果。','']

    def finish(self):
        self.w.active=1
        for s in self.w:s.sheet_view.tabSelected=(s.title==TASKS[1])
        for name in self.pages[6:]:
            s=self.w[name];s.row_dimensions[2].height=62
            for col in 'BCDE':s.column_dimensions[col].width=max(18,s.column_dimensions[col].width)
        self.w.save(self.file)
        self.md.write_text('\n'.join(self.text),encoding='utf8')
        w=load_workbook(self.file);old=load_workbook(OLD)
        assert len(w.sheetnames)==42 and w.sheetnames[:6]==TASKS and w.active.title==TASKS[1]
        for name,row,col,value in self.values:
            v=w[name].cell(row,col).value
            assert value==v or (isinstance(value,(float,int)) and math.isclose(v,value,abs_tol=1e-12)),(name,row,col)
        for s in old:
            for row in s:
                for c in row:
                    v=w[s.title][c.coordinate]
                    if c.data_type=='n' and c.value is not None:assert math.isclose(c.value,v.value,abs_tol=1e-12)
                    if c.comment:assert v.comment.text==c.comment.text
                    if c.hyperlink:assert v.hyperlink.target==c.hyperlink.target
        assert all(w['生成 · 发表与准入'].cell(i,1).hyperlink.target==p[-1] for i,p in enumerate(PAPERS,4))
        assert all(w[TASKS[1]].cell(i,j).hyperlink.location==f"'检索 · 归一化查询'!A{i-11}" for i in (15,16) for j in (2,3,5))
        refs=[*PINS,self.md,self.file,Path(__file__),ROOT/'scripts/retrieval_supplement.py',ROOT/'scripts/v1_diagnostics.py',
              ROOT/'tests/test_retrieval_supplement.py',REPORTS/'baseline_suite_v1_delivery.json']
        for f,rec in enumerate(read(RET/'summary.json')['files']):
            choice=RET/f'choices_{f}.npz';score=RET/f'scored_{f}.npz'
            assert sha(choice)==read(RET/'locked.json')['folds'][f]['choices'] and sha(score)==rec['scored']
            refs.extend((choice,score))
        receipt=dict(sha256={p.relative_to(ROOT).as_posix():sha(p) for p in refs},
                     scope='Post-hoc frozen outputs; no evidence of functional generation.',
                     original_sheets=37, new_sheets=self.pages[6:], supplementary_policies=27,queries=4058)
        with self.receipt.open('x',encoding='utf8') as f:json.dump(receipt,f,ensure_ascii=False,indent=2)
        print('Verified',len(w.sheetnames),'sheets and',len(self.values),'cells. Receipt',sha(self.receipt))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,default=REPORTS)
    book=Supplement(parser.parse_args().out)
    book.retrieval(read(RET/'summary.json')['results'],read(RUNS/'baseline_dpb_retrieval_v1/summary.json')['methods'])
    book.publications();book.diagnosis(read(DIAG));book.finish()
