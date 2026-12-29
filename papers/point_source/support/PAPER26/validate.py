"""PAPER26: inspect a snapshot or verify and summarize a completed run."""
from pathlib import Path
from statistics import median
from collections import Counter
import csv, hashlib, json, sys
root=Path(__file__).resolve().parents[1]
run=root/'runs'/sys.argv[1]
remote='./PAPER26'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
cfg=json.loads((run/'config/main.json').read_text())
logs=run/'logs'
records=[json.loads(s) for s in (run/'results/records.jsonl').read_text().splitlines()]
completed=(run/'SHA256SUMS').exists()
if completed:
    for item in (run/'SHA256SUMS').read_text().splitlines():
        h,file=item.split(None,1)
        assert sha(run/file)==h,file
assert records[0]['phase']=='env'
inputs={}
for item in (logs/'inputs.sha256').read_text().splitlines():
    h,x=item.split(None,1)
    if x.startswith(remote):assert sha(root/x[len(remote)+1:])==h
    elif x=='psf_gaussian_fit.npy':assert h=='781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0'
    else:assert sha(run/x)==h
    inputs[x]=h
inputs['protocol']=sha(root/'design/protocol.md')
inputs['upstream']='../PAPER08_首批与连续仿真性能/reference/jax_paper05.py'
inputs['psf_source']='./PAPER_JAX_1GZzRp/psf_gaussian_fit.npy'
write(root/'source_manifest.json',inputs)
status='running' if not completed else ('completed' if (logs/'exit').read_text().strip()=='0' and records[-1]['phase']=='done' else 'stopped')
a={}; ts=[]; results=[]
for r in records:
    phase=r['phase']
    if phase not in ['accuracy','scan','repeat']: continue
    s,n=r['s'],r['grid']
    if r.get('fft') and n>0:assert r['fft']==[f'{n},{n}']
    if phase=='accuracy':
        if r['status']=='pass':
            for k in ['screen','holdout','confirm']:assert max(r[k])<=cfg['epsilon']
        a[s,n]=r
    if phase in ['scan','repeat'] and r['status']=='ok':
        assert a[s,n]['status']=='pass'
        assert len(r['rows'])==(3 if phase=='scan' else 5)
        vals=[median(x['samples']) for x in r['rows']]
        assert abs(median(vals)-r['us_star'])<1.e-10
        assert max(max(x['errors']) for x in r['rows'])<=cfg['epsilon']
        ts.append(dict(s=s,n=n,phase=phase,batch=r['batch'],us=median(vals),min_trial=min(vals),max_trial=max(vals)))
for (s,n),r in a.items():
    row=dict(s=s,n=n,status=r['status'],fft=';'.join(r.get('fft',[])))
    for k in ['screen','holdout','confirm','edge']:
        row[k+'_pixel'],row[k+'_flux']=r.get(k,['',''])
    for phase in ['scan','repeat']:
        selected=[x for x in ts if (x['s'],x['n'],x['phase'])==(s,n,phase)]
        best=min(selected,key=lambda x:x['us']) if selected else {}
        row[phase+'_batch']=best.get('batch','')
        row[phase+'_us']=best.get('us','')
    results.append(row)
csvout(run/'results/summary.csv',results)
csvout(run/'results/time.csv',ts)
expected={(s,n) for s in cfg['fine'] for n in cfg['grids'] if n<=0 or n>=16*s}
if status=='completed':
    assert expected==set(a)
    assert all(r['scan_us'] and r['repeat_us'] for r in results if r['status']=='pass')
    assert all(r['status']!='error' or r['n']<=0 for r in results)
counts=Counter(r['phase']+'_'+r['status'] for r in records if 'status' in r)
meta=dict(id='PAPER26',run_id=run.name,status=status,start=(logs/'start').read_text().strip(),end=(logs/'end').read_text().strip() if completed else None,
          host='shao-NF5280M6',remote=remote,command='bash methods/start.sh',cwd=remote,protocol='design/protocol.md',env=records[0],lockfile='not collected',
          config=cfg,output='results/records.jsonl',inputs=inputs,counts=counts,sha256sums=sha(run/'SHA256SUMS') if completed else None)
write(run/'manifest.json',meta)
write(root/'record.json',dict(id='PAPER26',run=run.name,status=status,protocol='design/protocol.md',manifest='runs/'+run.name+'/manifest.json'))
write(root/'validation.json',dict(status=status,hashes_checked=completed,compiled_lengths_checked=sum(bool(row.get("fft")) for row in a.values()),valid_timing_cells=len(ts),counts=counts,scope='full' if status=='completed' else 'partial'))
print(status,counts)
for row in sorted([r for r in results if r['scan_us']],key=lambda x:x['scan_us']):
    print(row['s'],row['n'],row['scan_batch'],row['scan_us'],row['repeat_us'],row['edge_pixel'])
