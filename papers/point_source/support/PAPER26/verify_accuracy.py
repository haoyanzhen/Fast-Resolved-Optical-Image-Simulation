"""Check PAPER26 accuracy raw hashes, sample decisions, and aggregates."""
import json, csv, hashlib, sys
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
run=root/'runs'/sys.argv[1]
def save(p,value):p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def tab(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
remote='./PAPER26'
for line in (run/'SHA256SUMS').read_text().splitlines():
    h,p=line.split(None,1)
    assert digest(run/p)==h,p
inputs={}
for line in (run/'logs/inputs.sha256').read_text().splitlines():
    h,p=line.split(None,1)
    inputs[p]=h
    if p.startswith(remote): assert digest(root/p[len(remote)+1:])==h
    elif p=='psf_gaussian_fit.npy':assert digest(root.parents[1]/'data/gaussian_fitting'/p)==h
    else:assert digest(run/p)==h
assert (run/'logs/exit').read_text().strip()=='0'
records=[json.loads(x) for x in (run/'results/records.jsonl').read_text().splitlines()]
assert records[0]['phase']=='env' and records[-1]['phase']=='done'
assert max(records[0]['audit'])<=1e-12
cases=defaultdict(list)
for r in csv.DictReader((run/'results/cases.csv').open()):
    assert int(r['pass'])==(max(float(r['peak']),float(r['flux']))<=1e-5)
    cases[int(r['s']),int(r['grid'])].append(r)
cfg=json.loads((run/'config/accuracy.json').read_text())
expected={(int(s),n) for s,(lo,hi) in cfg['grid_ranges'].items() for n in range(lo,hi+1,2)}|{(int(s),n) for s,nums in cfg['extra'].items() for n in nums}
assert set(cases)==expected and len(expected)==len(records)-2
rows=[]; breakdown=[]; failed=[]
for r in sorted(records[1:-1],key=lambda r:(r['s'],r['grid'])):
    s,n=r['s'],r['grid']
    assert r['fft']==[f'{n},{n}']
    group=cases[s,n]
    assert len(group)==1054
    assert [max(float(x[k]) for x in group) for k in ('peak','flux')]==r['best']
    bad=[x for x in group if not int(x['pass'])]
    assert len(bad)==r['fails']
    assert (not bad)==(r['status']=='pass')
    if len(bad)<=20:failed.extend(bad)
    rows.append(dict(s=s,n=n,pass_count=len(group)-len(bad),failed=len(bad),max_pixel=r['best'][0],max_flux=r['best'][1]))
    for name,count in records[0]['count'].items():
        sub=[x for x in group if x['suite']==name]
        assert [int(x['case']) for x in sub]==list(range(count))
        breakdown.append(dict(s=s,n=n,suite=name,count=count,failed=sum(not int(x['pass']) for x in sub),max_pixel=max(float(x['peak']) for x in sub),max_flux=max(float(x['flux']) for x in sub)))
tab(run/'results/summary.csv',rows)
tab(run/'results/by_suite.csv',breakdown)
tab(run/'results/near_failures.csv',failed)
minima={}
for s in range(1,5):
    minima[s]=min((x['n'] for x in rows if x['s']==s and not x['failed']),default=None)
    print(s,minima[s],[(r['n'],r['failed']) for r in rows if r['s']==s])
meta=dict(id='PAPER26',run_id=run.name,status='completed',start=(run/'logs/start').read_text().strip(),end=(run/'logs/end').read_text().strip(),cwd=remote,host='shao-NF5280M6',command='bash methods/start_accuracy.sh',protocol='design/accuracy.md',protocol_digest=digest(root/'design/accuracy.md'),env=records[0],lockfile='not collected',inputs=inputs,config=cfg,outputs='results/cases.csv',sha256sums=digest(run/'SHA256SUMS'),minima=minima,grids=len(cases),n_rows=sum(map(len,cases.values())),passed=sum(not r['failed'] for r in rows))
save(run/'manifest.json',meta)
save(run/'validation.json',dict(status='completed',hashes_verified=True,per_case_verified=True,fft_verified=len(cases),minima=minima))
print(meta['start'],meta['end'],meta['sha256sums'],meta['grids'],meta['n_rows'],meta['passed'])
