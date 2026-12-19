"""Export the sealed R2 coverage tables, including complete per-query and per-start data."""
from pathlib import Path
import argparse
from hashlib import sha256
import json

import xlsxwriter


def main(out,dest,expected):
    def read(name):return json.loads((out/(name+'.json')).read_bytes())
    def sha(name):return sha256((out/(name+'.json')).read_bytes()).hexdigest()
    clusters=read('clusters');support=read('support');v=read('verify');d=read('curves');ref=read('reference_lock')
    if not (sha('clusters')==expected and clusters['support']==sha('support') and support['verify']==sha('verify')
            and v['curves']==sha('curves') and d['references']==sha('reference_lock') and d['search']==sha('locked')
            and d['details']==[sha('single_details'),sha('joint_details')]):raise ValueError('source digest mismatch')
    r1=json.loads((Path(__file__).resolve().parents[1]/'reports/PDDGen_Coverage_R1_depth.json').read_bytes())
    if dest.exists():raise FileExistsError(dest)
    book=xlsxwriter.Workbook(dest,{'strings_to_urls':False});book.set_properties({'title':'PDDGen · 搜索覆盖 R2','author':'PDDGen'})
    def style(**kw):return book.add_format(dict({'font_name':'Microsoft YaHei','font_size':10,'valign':'vcenter'},**kw))
    title=style(bold=True,bg_color='#103B4C',font_color='white',font_size=15,indent=1)
    sub=style(bg_color='#DEF0F1',font_color='#174D5E',indent=1,text_wrap=True)
    hd=style(bold=True,font_color='#FFFFFF',bg_color='#066E67',align='center',text_wrap=True)
    fmts={};num={'int':'#,##0','dec':'#,##0.00','pct':'0.0000%','d':'0.0000','pp':'+0.0000%;[Red]-0.0000%;0.0000%'}
    def fmt(k,alt):
        if (k,alt) not in fmts:
            fmts[k,alt]=style(bold=k=='key',font_color='#15394E',bg_color=('#EAF3F6' if alt else '#FFFFFF'),
                              indent=1,align=('left' if k in ('txt','key') else 'right'),text_wrap=k=='txt',
                              num_format=num.get(k,'General'))
        return fmts[k,alt]
    def table(name,label,description,fields,rows,height=24):
        w=book.add_worksheet(name);w.set_landscape();w.set_zoom(85);w.freeze_panes(3,1);w.hide_gridlines(2)
        w.set_margins(.25,.25,.4,.4);w.set_tab_color('#047671');w.set_footer('&LPDDGen    /    R2   ·   开发验证&R&P / &N')
        w.fit_to_pages(1,0);w.repeat_rows(0,2);w.merge_range(0,0,0,len(fields)-1,label,title);w.set_row(0,37)
        w.merge_range(1,0,1,len(fields)-1,description,sub);w.set_row(1,43);w.set_row(2,38)
        for j,(field,width,_) in enumerate(fields):w.set_column(j,j,width);w.write(2,j,field,hd)
        for i,row in enumerate(rows,3):
            if len(row)!=len(fields):raise ValueError(name)
            w.set_row(i,height)
            for j,(value,(_,_,kind)) in enumerate(zip(row,fields)):
                w.write(i,j,'—' if value is None else value,fmt(kind,i%2))
        w.autofilter(2,0,2+len(rows),len(fields)-1)
        return w
    def metric(row,key):return row['stats'][key]['mean']
    def ratio(x,m):return None if x is None else x*m
    def arm(p):return str(p)+' 群' if p else '独立采样'
    panels={'dpb':'外部结构','m7':'旧模型样本','val':'验证母体'}
    n=ref['counts']['dpb']
    table('先看结论','PDDGen  /  R2   ·   群数、深度与结构覆盖','实解码 1,310,720 次   |   8 条验证提示、7 个骨架   |   结构邻域：Morgan 指纹相似度 ≥ 0.40   |   不代表功能或全部化学空间。',
        [('问题',26,'key'),('实测结果',66,'txt'),('如何使用',56,'txt')],[
         ['之前搜了多少步？','128 次只有 32 次初始化与 3 轮反馈。16 群平均每群只有 0.53 轮既有父代又产出了可评分新母体。','解码次数、更新机会、有效轮数与谱系代数必须分开。'],
         ['一个群能覆盖多少？','单群 128 次平均覆盖 5.03 / 8,146；深入至 4,096 次平均 29.97 / 8,146。平均最优候选仅约第 7 代。','后代常跳得很远，但没有填满中间区域。看覆盖并集而非最大跳距。'],
         ['数量是否有用？','32,768 次总预算中，256 个独立起点各 128 次的并集为 2.69%；8 个起点各 4,096 次为 1.26%。','8 条提示都支持保留更多独立起点；不是迁移策略的独立效应。'],
         ['迁移是否更强？','8,192 次同预算，256 群为 1.36%，独立采样 0.81%。按共同可评分数量截断，差值区间跨零。','256 群是可用的广度试验档，64 群是深度对照。尚无证据说最优群数已找到。'],
         ['怎样定义基本覆盖？','本次 256 条短轨迹已见并集的 90% 约需 210 条；此时对整个外部库只有约 2.44%。','外部库 90% 没有达到。不能用局部饱和或宽松阈值代替。'],
         ['参照与统计','DPB 8,146、sci-Plex 验证 23、历史 M7 1,039，三套面板分开计。没有提供新增实测表型。','均先算每条提示自身并集，再平均；两随机重复不当作独立生物样本。']],55)
    table('旧版反馈','01  /  R1   ·   有效轮数','45 条提示 × 2 种子。首轮不属于反馈，末轮更新不再参与下一轮。更换后使用不包含首次填空；所有数均按固定群槽统计。',
          [('方案',19,'key'),('群槽总数',15,'int'),('每轮每群尝试',17,'int'),('平均有领头轮',17,'dec'),('有父且有新评分',19,'dec'),('换人后再用',16,'dec'),('从未用领头',17,'int'),('第 3 代 Top1',17,'int')],
          [[arm(p),a['island_trajectories'],a['attempts_per_island_round'],*[a['per_island'][k]['mean'] for k in ('feedback','productive','replaced_used')],a['per_island']['feedback']['hist'].get('0',0),a['depth']['top1']['hist'].get('3',0)] for p in [1,4,16] for a in [r1['arms'][f'M8_{p}']]])
    fields=[('尝试数',13,'int'),('轨迹数',13,'int'),('反馈上限',13,'int'),('有父且新增',15,'dec'),('最优深度',14,'dec'),('最深谱系',14,'dec'),('评分数',14,'dec'),('半径 R90',14,'d'),('母子跳距',14,'d'),('外部覆盖数',15,'dec'),('外部覆盖率',17,'pct'),('模型内覆盖率',17,'pct')]
    def single(x):return [x['budget'],x['starts'],x['budget']//32-1,*[metric(x,k) for k in ['productive_rounds','best_depth','max_depth','scored','radius90','step50']],metric(x,'dpb_0.4')*n,metric(x,'dpb_0.4'),metric(x,'m7_0.4')]
    table('单群深度','02  /  单群   ·   同一批 64 条轨迹随时间变化','每条提示保留预先固定的前 8 个起点。R90 为每条轨迹首位领头候选与其可评分后代的距离第 90 百分位，再跨轨迹平均；无后代为缺测。',fields,[single(x) for x in d['solo'] if x['starts']==64])
    table('单群全部起点','03  /  单群   ·   各档全部已跑样本','128 次及以内 2,048 条；256–1,024 次共 256 条；2,048–4,096 次共 64 条。不同档的样本量不同。',fields,[single(x) for x in d['solo'] if x['starts']==max(a['starts'] for a in d['solo'] if a['budget']==x['budget'])])
    union_fields=[('参考面板',18,'key'),('相似度 ≥',13,'d'),('独立起点',13,'int'),('每群尝试',13,'int'),('总尝试',15,'int'),('覆盖母体数',15,'dec'),('并集覆盖率',17,'pct'),('上档至本档增量',20,'pct'),('最低提示',15,'pct'),('最高提示',15,'pct'),('达 90% 提示数',17,'int')]
    def unionrow(x):return [panels[x['panel']],x['cut'],x['groups'],x['per_island'],x['total'],x['mean']*ref['counts'][x['panel']],x['mean'],x['marginal'],x['minimum'],x['maximum'],x['reached']]
    table('同预算分配','04  /  固定总尝试   ·   重启宽度与深度','同一提示的多个独立单群，互不迁移。列出不放回选取 P 条轨迹的所有组合平均值。增量是固定每群尝试数时相对于前一个群数档的增量，非与上一行做差。',union_fields,
          [unionrow(x) for x in sorted(d['unions'],key=lambda z:(z['total'],-z['groups'])) if x['cut']==.4 and x['panel']=='dpb' and x['total']>=1024])
    table('全部并集','05  /  3 个参照 × 5 档相似度   ·   起点并集','主口径 0.40，越高越严格。覆盖增量按相同面板、相同阈值、相同单群预算的上一群数档定义。',union_fields,[unionrow(x) for x in d['unions']])
    table('共享搜索','06  /  同起点   ·   24 轮共享档案','8 条提示 × 2 份随机流。每轨迹先共享 2,048 次起池，再 24 × 256 次，含独立采样对照。有效群数按新增评分的逆集中度计算，空轮按 0。',
          [('策略',16,'key'),('总尝试',12,'int'),('平均评分',14,'dec'),('不同骨架',14,'dec'),('初始领头',14,'dec'),('有效群数',14,'dec'),('每群有效轮',16,'dec'),('最优深度',14,'dec'),('覆盖母体',14,'dec'),('外部覆盖率',16,'pct'),('模型内覆盖率',17,'pct'),('验证覆盖率',16,'pct')],
          [[arm(x['p']),x['budget'],metric(x,'scored'),metric(x,'scaffolds'),*[metric(x,k) if x['p'] and x['budget']>2048 else None for k in ('initial_occupied','mean_effective','productive_rounds')],metric(x,'best_depth'),metric(x,'dpb_0.4')*n,*[metric(x,k) for k in ('dpb_0.4','m7_0.4','val_0.4')]] for x in d['joint']])
    table('等评分复核','07  /  事后诊断   ·   截取相同数量的新增评分','第一组截至初始后 100 个新评分；第二组逐提示及随机流截至所有策略共同满足的数量；第三组只比较 64 与 256 群。截断前缀不是固定墙钟。',
          [('对照口径',26,'key'),('策略',16,'txt'),('总评分',17,'dec'),('新增评分',17,'dec'),('截断时尝试',20,'dec'),('覆盖母体数',17,'dec'),('外部覆盖率',17,'pct')],
          [[{'first100':'新增 100','matched_min':'全部策略配对','pairwise_256_64':'64 与 256 配对'}[k],arm(int(p)),*[a[z] for z in ('calls','new_calls','attempt_prefix','covered','fraction')]] for k,rec in v['equal_score_prefix'].items() for p,a in sorted(rec['summary'].items(),key=lambda e:int(e[0]))])
    table('七骨架配对','08  /  合并重复母体   ·   按 7 个骨架等权','0 代表独立采样；256-0 表示 256 群减独立采样。growth 是从 3,072 次到 8,192 次的相对优势变化。区间为探索性配对 t 区间，不是盲测。',
          [('比较',27,'key'),('口径',19,'txt'),('胜出骨架',15,'int'),('总骨架',14,'int'),('差值',20,'pp'),('区间下界',20,'pp'),('区间上界',20,'pp')],
          [[k,mode,x['wins'],x['n'],x['delta'],*x['interval']] for k,z in clusters['contrasts'].items() for mode,x in [('覆盖差',z)]+([('growth',z['growth'])] if 'growth' in z else [])])
    table('局部与绝对','09  /  看清分母   ·   已见并集 ≠ 整个外部库','至少 6/8 条提示的子集期望覆盖达到已见并集的目标比例。非全库目标。半样本覆盖率是前后两半起点的双向交集召回均值。',
          [('每群尝试',14,'int'),('起点上限',14,'int'),('绝对覆盖',16,'pct'),('80% 需群',14,'int'),('90% 需群',14,'int'),('95% 需群',14,'int'),('相对 90% 时\n全库覆盖',19,'pct'),('仅单群覆盖占比',19,'pct'),('半样本互相召回',19,'pct')],
          [[a['each'],a['n'],a['union_fraction'],*[a['relative_count'][k] for k in ('0.8','0.9','0.95')],a['at_relative90'],a['singleton_share'],a['split_half_recall']] for a in support['results']])
    detail_fields=[('提示编号',13,'int'),('流编号',14,'int'),('群数',12,'int'),('总尝试',13,'int'),('可评分',13,'int'),('骨架',13,'int'),('反馈轮数',14,'int'),('有效轮/群',15,'dec'),('最大深度',14,'int'),('最优深度',14,'int'),('外部覆盖',16,'pct'),('历史样本',15,'pct'),('验证覆盖',15,'pct')]
    for label,tag in [('单群明细','single'),('迁移明细','joint')]:
        table(label,label+'   /   按提示及随机流保留各检查点','每行是同一条轨迹到检查点的前缀，分母不可跨检查点累加。单群流编号是预先固定的起点序号，0 群为无反馈的独立对照。',detail_fields,
              [[x['query'],x.get('stream',x.get('seed')),x.get('p',1),x['budget'],x['scored'],x['scaffolds'],x['rounds'] if x.get('p',1) else 0,x['productive_rounds'],x['max_depth'],x['best_depth'],x['dpb_0.4'],x['m7_0.4'],x['val_0.4']] for x in read(tag+'_details')],20)
    book.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--expected',required=True);args=p.parse_args();main(args.out,args.dest,args.expected)
