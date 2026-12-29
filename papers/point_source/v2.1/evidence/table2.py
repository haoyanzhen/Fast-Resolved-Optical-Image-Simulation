"""Export unrounded points for Table 2. Run python evidence/table2.py."""
from pathlib import Path
import csv
from selection import read_csv, timing_records, memory_records
e = Path(__file__).parent
walls = {}
for r in timing_records(e):
    if r['plotted_wall']=='yes' and r.get('wall_median_us_per_star'):
        walls.setdefault((r['backend'],r['method']),{})[int(r['batch'])]=float(r['wall_median_us_per_star'])
peaks=memory_records(e)
for row in read_csv(e/'derived.csv'):
    m=row['method']
    b=int(row['table2_batch'])
    walls['cuda',m]={b:float(row['table2_wall_us'])}
    peaks['cuda',m,b]=int(float(row['table2_peak_MiB'])*2**20)
with (e/'table2.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['device','method','timing_batch','stars_per_call','wall_us_per_star','peak_MiB'])
    for (dev,m),bybatch in sorted(walls.items()):
        b=min(bybatch,key=bybatch.get)
        n=1 if m.startswith('galsim_') else b
        writer.writerow([dev,m,b,n,bybatch[b],peaks[dev,m,n]/2**20])
