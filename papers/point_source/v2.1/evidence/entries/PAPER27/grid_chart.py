"""Render one PAPER27 run: .venv/bin/python -B .../methods/grid_chart.py RUN_ID"""
from pathlib import Path
import sys, csv, math
from PIL import Image,ImageDraw,ImageFont
base=Path(__file__).resolve().parents[1]
run=base/'runs'/sys.argv[1]
with (run/'results/summary.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==15 and all(int(r['pass_count'])==1054 for r in rows)
W,H=1480,1260
img=Image.new('RGB',(W,H),'white')
draw=ImageDraw.Draw(img)
ink='#152D43'; muted='#4A6171'; light='#E4EAF0'; teal='#007667'
def label(x,y,s,size=22,color=ink,bold=False,align='l'):
    cn=any(ord(c)>1000 for c in s)
    face=('STHeiti Medium.ttc' if bold else 'STHeiti Light.ttc') if cn else ('Supplemental/Arial Bold.ttf' if bold else 'Supplemental/Arial.ttf')
    path=Path('/System/Library/Fonts')/face
    if not path.exists(): path=Path('NotoSansCJK-Regular.ttc' if cn else 'DejaVuSans.ttf')
    font=ImageFont.truetype(str(path),size)
    draw.text((x,y),s,font=font,fill=color,anchor=align+'m')
label(55,52,'不同空间周期下的 FFT 精度与单星耗时',38,bold=True)
label(1425,52,'PAPER27    /    A100',22,teal,True,'r')
label(55,110,'主轮   ·   三高斯   ·   16 × 16 像素   ·   每组 1,054 条记录   ·   误差列为逐例最大值，单位为 ppm，达标上限为 10 ppm',23,muted)
for x,t in [(90,'周期'),(240,'逆变换网格'),(425,'像素误差'),(595,'通量误差'),(780,'扫描最低'),(959,'复测最低'),(1312,'复测最佳批量')]:
    label(x,172,t,21,muted,True,'m')
mx=max(float(r['repeat_us']) for r in rows)
for i,(method,name) in enumerate([('fft_xy','双轴解析 FFT'),('fft_2d','二维解析 FFT'),('jax','JAX-GalSim  ·  每轴两倍细分')]):
    group=sorted((r for r in rows if r['method']==method),key=lambda r:int(r['period']))
    assert [int(r['period']) for r in group]==[26,27,28,30,32]
    best=min(group,key=lambda r:float(r['repeat_us']))
    y=199+310*i
    draw.rectangle((42,y,1438,y+46),fill='#EAF1F6')
    label(58,y+23,name,24,bold=True)
    for j,r in enumerate(group):
        yy=y+72+j*50
        win=r is best
        if win:draw.rectangle((42,yy-23,1438,yy+23),fill='#E4F6EF')
        color=teal if win else ink
        n=int(r['grid'])
        for x,t in [(90,r['period']),(240,f'{n} × {n}'),(425,f"{float(r['max_pixel'])*1e6:.3f}"),(595,f"{float(r['max_flux'])*1e6:.3f}"),(780,f"{float(r['scan_us']):.5f}"),(959,f"{float(r['repeat_us']):.5f}"),(1312,f"{int(r['repeat_batch']):,}")]:
            label(x,yy,t,23,color,win,'m')
        draw.rectangle((1040,yy-6,1040+155*float(r['repeat_us'])/mx,yy+6),fill=teal if win else '#96ADC2')
draw.line((42,1135,1438,1135),fill=light,width=2)
label(55,1171,'耗时为完整主机往返的单星墙钟中位数（µs/星），越短越快。扫描与复测分别在各自批量中取最低值。',22,muted)
label(55,1213,'绿色为各方法本轮复测最低值，条形同尺度。每批 16,384 星的往返耗时有跨轮波动，详见独立复核。',22,muted)
out=base/'analysis'/sys.argv[1]
out.mkdir(exist_ok=True,parents=True)
img.save(out/'grid_chart.png')

