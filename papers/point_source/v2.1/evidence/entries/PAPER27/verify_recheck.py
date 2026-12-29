import hashlib, json, csv,sys
from statistics import median
from pathlib import Path
from collections import defaultdict,Counter
root=Path(__file__).resolve().parents[1]
run=root/'runs'/sys.argv[1]
out=run/'results'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def tab(name,data):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
def ptile(vals,q):
    v=sorted(vals); x=(len(v)-1)*q; lo=int(x)
    return v[lo]+(v[min(lo+1,len(v)-1)]-v[lo])*(x-lo)
remote='./PAPER27'
done=(run/'SHA256SUMS').exists()
if done:
    for line in (run/'SHA256SUMS').read_text().splitlines():
        digest,p=line.split(None,1)
        assert digest==sha(run/p),p
    assert (run/'logs/exit').read_text().strip()=='0'
inputs={}
for line in (run/'logs/inputs.sha256').read_text().splitlines():
    digest,p=line.split(None,1)
    inputs[p]=digest
    if p.startswith(remote):assert digest==sha(root/p[len(remote)+1:]),p
    elif p=='psf_gaussian_fit.npy': assert digest==sha(root.parents[1]/'data/gaussian_fitting'/p)
    else:assert digest==sha(run/p)
assert done
data=[json.loads(x) for x in (out/'raw.jsonl').read_text().splitlines()]
assert data[-1]['phase']=='done'
rows=data[1:-1]
assert len(rows)==360
samples={}; faults=[];numa=Counter()
for row in rows:
    vals=[median(z['samples']) for z in row['rows']]
    assert len(vals)==3 and median(vals)==row['us']
    assert all(len(z['samples'])==7 and max(z['errors'])<=1e-5 for z in row['rows'])
    faults.extend(z['faults'] for z in row['rows']);numa[tuple(z.split('=')[0] for z in row['numa'])]+=1
    samples[row['round'],*row['key'],row['batch']]=row['us']
periods=[26,27,28,30,32]
table=[]
for m in ['fft_xy','fft_2d']:
    for b in [10000,12288,16384]:
        wins=Counter(min(periods,key=lambda p:samples[r,m,p,b]) for r in range(12))
        for p in periods:
            vals=[samples[r,m,p,b] for r in range(12)]
            table.append(dict(method=m,period=p,batch=b,us=median(vals),p10=ptile(vals,.1),p90=ptile(vals,.9),wins=wins[p]))
            if p==26:print(m,b,[round(x,5) for x in vals])
tab('stability.csv',table)
tab('rounds.csv',[dict(round=r,method=m,period=p,batch=b,us=v) for (r,m,p,b),v in samples.items()])
print('numa_keys',numa,'nonzero faults',sum(x!=0 for x in faults),max(faults))
save(run/'manifest.json',dict(experiment='PAPER27',id=run.name,host='shao-NF5280M6',cwd=remote,command='bash methods/start_recheck.sh',status='completed',exit=0,start=(run/'logs/start').read_text().strip(),end=(run/'logs/end').read_text().strip(),env=data[0],lockfile='not collected',inputs=inputs,plan=json.loads((run/'config/plan.json').read_text()),protocol='design/recheck.md',protocol_hash=sha(root/'design/recheck.md'),sha256sums=sha(run/'SHA256SUMS'),outputs=['results/raw.jsonl','results/stability.csv','results/rounds.csv']))
save(run/'validation.json',dict(rounds=12,cells=len(samples),hashes=True,errors_pass=True,numa_keys=str(numa),fault_count=sum(faults),nonzero_fault_groups=sum(x!=0 for x in faults)))
