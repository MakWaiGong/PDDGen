"""Summary chart from the locked R2 results, without reading molecule or response data."""
from pathlib import Path
import argparse
import json
import hashlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter


def draw(out,dest,font,expected):
    data=(out/'curves.json').read_bytes()
    if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('changed coverage curves')
    if dest.exists():raise FileExistsError(dest)
    d=json.loads(data);font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42})
    fig=plt.figure(figsize=(12.4,6.2),facecolor='#F6F9FA')
    ink,muted,teal,orange='#103B4C','#456576','#007F78','#B85125'
    def text(x,y,t,size,color=ink,**kw):fig.text(x,y,t,fontsize=size,color=color,**kw)
    text(.049,.93,'PDDGen   /   R2     ·     结构覆盖实验',11,teal,weight='bold')
    text(.048,.845,'相同尝试预算下，更多起点覆盖了更多参考结构',20,weight='bold')
    text(.05,.79,'外部参照 8,146 个母体 · Morgan 指纹 Tanimoto ≥ 0.40 · 分别计算每条提示的覆盖并集，再对 8 条提示取平均',10.6,muted)
    ax=fig.add_axes([.095,.253,.378,.39]);bx=fig.add_axes([.572,.253,.38,.39])
    for a in [ax,bx]:
        a.set_facecolor('#F6F9FA');a.spines[['top','right','left']].set_visible(False)
        a.spines['bottom'].set_color('#C7D8DC');a.tick_params(length=0,pad=7,labelcolor=muted)
        a.grid(axis='y',color='#D9E4E6',lw=.8);a.set_axisbelow(True)
        a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}%'))
    text(.049,.70,'A    独立重启  /  每条提示 32,768 次',12,weight='bold')
    text(.537,.70,'B    共享初始池  /  每条提示 8,192 次',12,weight='bold')
    rows=sorted((v for v in d['unions'] if v['total']==32768 and v['panel']=='dpb' and v['cut']==.4),key=lambda x:x['groups'])
    vals=[v['mean']*100 for v in rows];x=range(len(rows));ax.bar(x,vals,color=['#A9BDC2','#508F99',teal],width=.57)
    ax.set_xticks(list(x),[f"{v['groups']} 群\n× {v['per_island']:,} 次" for v in rows]);ax.set_ylim(0,3.15);ax.set_yticks([0,1,2,3])
    for j,y in enumerate(vals):ax.text(j,y+.07,f'{y:.2f}%',color=ink,ha='center',fontsize=11,weight='bold')
    rows=[v for v in d['joint'] if v['budget']==8192];vals=[v['stats']['dpb_0.4']['mean']*100 for v in rows]
    bx.bar(range(len(rows)),vals,width=.67,color=[orange,'#ACC1C5','#91B3BB','#659DA6','#298B8D',teal]);bx.set_ylim(0,1.62)
    bx.set_xticks(range(len(rows)),['独立' if not v['p'] else str(v['p'])+' 群' for v in rows]);bx.set_yticks([0,.5,1,1.5])
    for j,y in enumerate(vals):bx.text(j,y+.045,f'{y:.2f}%',color=ink,ha='center',fontsize=10,weight='bold')
    text(.05,.102,'两图预算、起点和纵轴不同。A 为无迁移的独立单群；B 为共同 2,048 次初始化后再运行 24 轮，每轮全局 256 次。',10,muted)
    text(.05,.048,'把实际评分次数也配平后，B 中 256 群与独立采样的差值区间跨零。这里的覆盖不等同于功能命中，也不代表全部化学空间。',10,ink)
    fig.savefig(dest,dpi=145,facecolor=fig.get_facecolor());plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--dest',type=Path,required=True)
    p.add_argument('--expected',required=True);p.add_argument('--font',type=Path,required=True)
    args=p.parse_args();draw(args.out,args.dest,args.font,args.expected)
