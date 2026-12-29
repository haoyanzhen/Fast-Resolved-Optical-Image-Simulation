"""Draw the appendix figure from the batch sweep and complete eight-star repeat."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np

root = Path(__file__).resolve().parents[1]
def load(name):
    with (root / 'evidence' / name).open() as stream:
        return {int(row['batch']):row for row in csv.DictReader(stream)}

records = load('archive-batch-2048.csv')
repeat = load('archive-batch-repeat8.csv')
assert list(repeat) == [8]
records.update(repeat)
batch = sorted(records)
assert batch == [2**i for i in range(15)]
def series(key):
    return np.array([float(records[b][key]) for b in batch])

mpl.rcParams.update({'font.family':['Songti SC','DejaVu Sans'], 'font.size':11, 'pdf.fonttype':42})
fig, (a,b) = plt.subplots(1,2,figsize=(9.1,3.0), layout='constrained')
for ax in (a,b):
    ax.set_xscale('log',base=2)
    ax.set_xlim(.70,22000)
    exponents = range(0, len(batch), 2)
    ax.set_xticks(batch[::2], [rf"$2^{{{power}}}$" for power in exponents], fontsize=8)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel('每批星数')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.17)
for key,label,color,style in [('build_us_star','建表（含写入）','#225681','o-'),('lookup_us_star','查表','#ae5127','s-'),('direct_us_star','直接 erf','#327361','^--')]:
    a.plot(batch,series(key),style,c=color,ms=3.5,mfc='white',lw=1.25,label=label)
a.set(yscale='log',ylabel='单星耗时（μs）',title='（a）建表、查表与直接积分')
a.yaxis.set_major_formatter(FuncFormatter(lambda y,_: f'{y:g}'))
a.legend(frameon=False,fontsize=9)
lo,hi,pred=map(series,('observed_lower_ratio','observed_upper_ratio','prediction_ratio'))
assert np.all((1.3<=lo)&(lo<hi)&(hi<=1.4)) and np.all((1.3<=pred)&(pred<=1.4))
b.plot(batch,pred,'--',lw=1.4,c='#225681',label='预测')
b.errorbar(batch,(lo+hi)/2,yerr=(hi-lo)/2,fmt='none',ecolor='#ae5127',elinewidth=1.5,capsize=3.2,capthick=1.2,label='实测区间')
b.set(ylim=(1.3,1.4),ylabel='摊销星数 / 模板数',title='（b）摊销比')
b.set_yticks([1.3,1.4],['1.3','1.4'])
b.legend(frameon=False,fontsize=9,loc='lower left')
fig.savefig(root/'picture/archive-batch-2048.pdf')
