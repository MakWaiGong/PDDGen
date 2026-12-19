"""Create the development workbook solely from already locked aggregate results."""
from pathlib import Path
import argparse
import hashlib
import json

import xlsxwriter


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--audit',required=True);p.add_argument('--xlsx',type=Path,required=True)
    args=p.parse_args();out=args.out
    if file_hash(out/'audit.json')!=args.audit:raise ValueError('audit mismatch')
    audit=read(out/'audit.json')
    for name,sha in audit['evidence'].items():
        if file_hash(out/name.replace('\\','/'))!=sha:raise ValueError('stale evidence: '+name)
    r=read(out/'scores.json');g=read(out/'generation/scores.json');s=read(out/'supplement/scores.json')
    t=read(out/'retrieval/scores.json');f=read(out/'generation/failure_audit.json')
    if f['locked']!=g['generation_lock']:raise ValueError('unmatched failure audit')
    if args.xlsx.exists():raise FileExistsError(args.xlsx)
    book=xlsxwriter.Workbook(args.xlsx,{'strings_to_urls':False})
    book.set_properties({'title':'PDDGen | 响应函数开发验证 R1','author':'PDDGen'})
    def fmt(**opts):return book.add_format({'font_name':'Microsoft YaHei','font_size':10,'valign':'vcenter',**opts})
    title=fmt(bold=True,bg_color='#153650',font_color='white',font_size=16,indent=1)
    note=fmt(font_color='#234E66',bg_color='#E4F2F4',indent=1,text_wrap=True)
    header=fmt(font_color='white',bold=True,bg_color='#006C66',align='center',text_wrap=True)
    cache={}
    def cell(kind,alt):
        if (kind,alt) not in cache:
            cache[kind,alt]=fmt(bg_color='#EDF5F6' if alt else '#FFFFFF',font_color='#143754',
                                bold=kind=='key',indent=1,align='left' if kind in ('key','txt') else 'right',
                                text_wrap=kind=='txt',num_format={'float':'0.000000000','rate':'0.00%',
                                'sci':'0.000E+00','small':'0.0000','int':'#,##0'}.get(kind,'General'))
        return cache[kind,alt]
    def sheet(label,caption,tip,fields,data,height=26):
        ws=book.add_worksheet(label);ws.hide_gridlines(2);ws.set_zoom(90);ws.set_landscape();ws.fit_to_pages(1,1)
        ws.set_tab_color('#107977');ws.set_margins(.25,.25,.45,.45);ws.set_footer('&LPDDGen   /   仅开发验证&R&P / &N')
        end=len(fields)-1;ws.merge_range(0,0,0,end,caption,title);ws.set_row(0,38)
        ws.merge_range(1,0,1,end,tip,note);ws.set_row(1,44);ws.set_row(2,36);ws.freeze_panes(3,1)
        for j,(name,width,kind) in enumerate(fields):
            ws.set_column(j,j,width);ws.write(2,j,name,header)
        for i,row in enumerate(data,3):
            if len(row)!=len(fields):raise ValueError(label)
            ws.set_row(i,height)
            for j,(_,_,kind) in enumerate(fields):
                v=row[j];ws.write(i,j,'—' if v is None else v,cell(kind,i%2))
        ws.autofilter(2,0,2+len(data),end)
    key=('模型或策略',22,'key')
    sheet('结论','PDDGen  /  响应函数与生成质量 · R1','sci-Plex 开发验证  |  单张 RTX 4070  |  30 组新训练  |  80,640 次主试验 + 23,040 次旧权重补测。所有标签均来自已有数据。',
          [('问题',23,'key'),('证据',68,'txt'),('建议与边界',55,'txt')],[
          ['是否换预测器？','M5 交互增益为负；M5 与加性模型的配对差值区间跨零。八条件函数的邻域排序未表现出正相关。','保留原预测器和 M2。新模型只作开发对照。'],
          ['要不要用约束？','固定 v1 权重，合法去重产率从 2.75% 到 8.69%；可重编码母体从 317 增至 904。','单独保留约束选项。语法不保证化学合法。'],
          ['是否识别目标？','M5 在八条件检索中约 97.5% 的 MSE 降幅来自候选自身幅度项；实测方向并未稳定优于随机。','用同幅度候选进一步验证方向辨识，不能用 MSE 代替。'],
          ['要不要扩种群？','每轨迹 128 次，16 群平均只有 2.81 个群在起始轮获得领头候选，平均骨架数低于单群。','暂不扩大，不能外推到百万级。实际评分次数不同。'],
          ['是否有功能命中？','2,746 个入选位置，匹配第二重复实测 0 个，功能命中不可计算。','仅结构和代理诊断；验证集用于选模，并非盲测。'],
          ['分母与符号','产率分母为全部尝试；可评分数排除规范化后超长者。— 表示不可定义或不适用。','详情与复查命令见随附报告。数值是冻结快照。']],55)
    order=['M0','M1_old','M1','M2','scale','concat','M3','M4','M5']
    sheet('响应预测','01  /  骨架留出 · 响应预测','训练 103 母体，验证 23 母体、21 骨架、363 行。M1_old 为原去分子重训，M1 为条件均值。新模型为 5 个种子得分均值。',
          [key,('运行数',11,'int'),('变化 MSE ↓',19,'float'),('变化 PCC ↑',17,'small'),('变化余弦 ↑',17,'small'),('交互增益 ↑',18,'sci'),('条件内秩相关 ↑',19,'small'),('整面板秩相关 ↑',19,'small')],
          [[a,*[r['arms'][a][v] for v in ('runs','mse','pcc','cosine','gain','rank')],s['full_panel']['macro'].get(a)] for a in order])
    sheet('配对差值','02  /  响应差值 · 左减右','逐一删除验证骨架、重算评测投影，按正态近似给出 95% 区间。区间固定已选择模型，不含选模或共享训练数据的不确定性。',
          [('比较',22,'key'),('指标',15,'txt'),('差值',19,'sci'),('区间下界',19,'sci'),('区间上界',19,'sci'),('逐删最小',19,'sci'),('逐删最大',19,'sci')],
          [[a,m,d['delta'],*d['jackknife95_normal'],*d['leave_one_range']] for a,c in r['contrasts'].items() for m,d in c.items()])
    sheet('实测检索','03  /  留出候选库 · 实测 Top 5','第一重复目标，排除同骨架，第二重复候选实测。随机指均匀抽取的精确期望。幅度项 + 内积项 = 相对随机的 MSE 差。',
          [key,('查询口径',15,'txt'),('查询数',12,'int'),('实测 MSE ↓',19,'float'),('实测余弦 ↑',16,'small'),('MSE 差',18,'sci'),('幅度项',18,'sci'),('内积项',18,'sci')],
          [[a,'单条件' if mode=='single' else '八条件',t[mode]['tasks'],row['mse']['value'],row['cosine']['value'],row['mse']['minus_random'],
            *[audit['retrieval_terms'][mode].get(a,{}).get(z) for z in ('delta_energy','delta_negative_twice_dot')]]
           for mode in ['single','panel'] for a,row in t[mode]['scores'].items()])
    arms=['M5raw','M6','M7','M7_swap','M8_1','M8_4','M8_16']
    sheet('生成与搜索','04  /  同尝试预算 · 不代表同实际调用','每策略 45 条提示 × 2 种子 × 128 次。有效群按新增可评分产出计算，仅统计初始阶段后有产出的轮。M7_swap 为同背景错配。',
          [key,('尝试',12,'int'),('合法',12,'int'),('合法去重',13,'int'),('产率 ↑',13,'rate'),('可评分',13,'int'),('满五名 /90',14,'int'),('平均骨架',14,'small'),('有效群',13,'small'),('实测覆盖数',15,'int')],
          [[a,d['attempts'],d['valid'],d['unique'],d['unique_yield'],d['counts']['ok'],d['filled'],d['mean_scaffolds'],d['effective_nonempty'],d['assessed_matches']] for a in arms for d in [g['arms'][a]]])
    sheet('失败定位','05  /  化学检查与标准化未通过','首个失败标志是定位信息，不是唯一原因。严格解析和其余规范化失败单列。空输出、初次解析失败不属于本表分解。',
          [key,('化学类总数',19,'int'),('属性检查',19,'int'),('Kekulé 化',19,'int'),('严格解析',19,'int'),('其他策略',19,'int')],
          [[a,sum(d.values()),*[d.get(z,0) for z in ('SANITIZE_PROPERTIES','SANITIZE_KEKULIZE','strict_parse','other_policy_or_cleanup')]] for a in arms for d in [f['counts'][a]]])
    sheet('旧权重补测','06  /  原 v1 权重与相同噪声 · 无条件采样','不做自适应搜索，不使用目标。覆盖按 90 条随机轨迹统计，不同于旧的条件生成任务，不能与历史命中率直接对比。',
          [key,('尝试数',16,'int'),('合法去重',17,'int'),('产率 ↑',16,'rate'),('可重编码',17,'int'),('满五名 /90',17,'int'),('平均骨架',16,'small')],
          [[a,d['attempts'],d['unique'],d['unique']/d['attempts'],d['eligible'],d['filled'],d['scaffolds']] for a in ['raw','grammar'] for d in [s['decoder'][a]]])
    sheet('训练逐次','07  /  30 组训练记录','各组最多 120 次更新，按最小验证行 MSE 选择。末轮误差单列，检查后续过拟合。',
          [key,('最佳步',12,'int'),('头部参数',14,'int'),('变化 MSE',19,'float'),('末轮 MSE',19,'float'),('变化 PCC',14,'small'),('交互增益',18,'sci'),('重载最大差',16,'sci')],
          [[a,*[d[k] for k in ('step','head_parameters','mse','terminal_mse','pcc','gain','replay_max')]] for a,d in r['results'].items() if 'step' in d])
    sheet('生成逐次','08  /  每种子生成结果','同一策略两个种子的合法去重母体数、可评分数和填满五名的查询数量分别列出。',
          [key,('种子',13,'int'),('尝试数',15,'int'),('合法去重',16,'int'),('产率',15,'rate'),('可评分',16,'int'),('满五名 /45',18,'int'),('平均骨架',18,'small')],
          [[a,i,d['attempts'],d['unique'],d['unique_yield'],d['counts']['ok'],d['filled'],d['mean_scaffolds']] for a in arms for i in [29,31] for d in [g['per_seed'][f'{a}_{i}.jsonl']]])
    book.close()


if __name__=='__main__':main()
