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
p22=next(root.parent.glob('PAPER22*/methods/main/spectral.py'))
assert p22.read_text().replace('subdivisions=None, fwhm=1.5','subdivisions=None, fwhm=1.5, period=None').replace('py = px = max(', 'py = px = period or max(')==(root/'methods/spectral.py').read_text()
p26=next(root.parent.glob('PAPER26*/runs/*_accuracy/results/cases.csv'))
old={}
for r in csv.DictReader(p26.open()):
    if r['s']=='2':old[int(r['grid']),r['suite'],int(r['case'])]=[float(r['peak']),float(r['flux'])]
records=[json.loads(line) for line in (out/'raw.jsonl').read_text().splitlines()]
env=[r for r in records if r['phase']=='environment']
assert len(env)==2 and len({r['input_sha'] for r in env})==1
assert all(max(r['audit'])<1e-12 for r in env)
cases=defaultdict(list); cross=0
for engine in ['torch','jax']:
    for row in csv.DictReader((out/(engine+'_cases.csv')).open()):
        key=row['method'],int(row['period'])
        pair=float(row['peak']),float(row['flux'])
        assert int(row['pass'])==(max(pair)<=1.e-5)
        cases[key].append((row['suite'],int(row['case']),pair))
        if engine=='jax':
            delta=max(abs(a-b) for a,b in zip(pair,old[2*key[1],row['suite'],int(row['case'])]))
            cross=max(cross,delta)
assert cross<1e-12
plan=json.loads((run/'config/plan.json').read_text())
main={}
raw=[]
checks=defaultdict(set)
for rec in records:
    phase=rec['phase']
    if phase in ('environment','done'):continue
    key=tuple(rec['key']); m,l=key
    n=l*2 if m=='jax' else l
    if m=='jax':assert rec['stats']['fft']==[f'{n},{n}']
    else:assert rec['stats']['grid']==[l,l,3]
    if phase=='accuracy':
        data=cases[key]
        assert len(data)==1054
        assert Counter(x[0] for x in data)=={'screen':15,'holdout':24,'full':232,'screen26':256,'holdout26':256,'confirm26':256,'edge26':15}
        assert len(set(x[:2] for x in data))==1054
        assert [max(x[2][i] for x in data) for i in range(2)]==rec['maxima']
        assert sum(max(x[2])<=1e-5 for x in data)==rec['passed']==1054
        main[key]=dict(method=m,period=l,grid=n,pass_count=rec['passed'],max_pixel=rec['maxima'][0],max_flux=rec['maxima'][1])
    else:
        b=rec['batch'];rows=rec['rows'];engine=rec['engine']
        checks[b].add(rec['star_sha'])
        assert len(rows)==plan[phase][engine+'_trials']
        assert all(len(r['samples'])==plan[engine+'_samples'] and min(r['samples'])>0 and max(r['errors'])<=1e-5 for r in rows)
        vals=[median(x['samples']) for x in rows] if len(rows)>1 else rows[0]['samples']
        assert median(vals)==rec['us']
        raw.append(dict(method=m,period=l,grid=n,phase=phase,batch=b,us=median(vals),p10=ptile(vals,.1),p90=ptile(vals,.9)))
assert all(len(s)==1 for s in checks.values())
assert len(main)==15
for (m,l),r in main.items():
    for phase in ['scan','repeat']:
        cells=[u for u in raw if u['method']==m and u['period']==l and u['phase']==phase]
        if done:
            if phase=='scan':expected=plan['batches']
            else:
                lo=max(0,min(plan['batches'].index(r['scan_batch'])-1,len(plan['batches'])-3))
                expected=plan['batches'][lo:lo+3]
            assert sorted(x['batch'] for x in cells)==expected
        x=min(cells,key=lambda u:u['us']) if cells else {}
        r[phase+'_batch']=x.get('batch','');r[phase+'_us']=x.get('us','')
    print(m,l,r['scan_batch'],r['scan_us'],r['repeat_batch'],r['repeat_us'])
tab('summary.csv',list(main.values()));tab('timing.csv',raw)
if done:
    assert sum(r['phase']=='done' for r in records)==2
    sources={str(p):sha(p) for p in [p22,p26,next(root.parent.glob('PAPER26*/methods/accuracy26.py')),next(root.parent.glob('PAPER26*/methods/sweep.py')),next(root.parent.glob('PAPER22*/methods/main/benchmark.py')),root/'design/protocol.md']}
    save(root/'source_manifest.json',dict(inputs=inputs,upstream=sources))
    save(run/'manifest.json',dict(experiment='PAPER27',id=run.name,host='shao-NF5280M6',cwd=remote,command='bash methods/start.sh',status='completed',exit=0,start=(run/'logs/start').read_text().strip(),end=(run/'logs/end').read_text().strip(),env=env,lockfile='not collected',inputs=inputs,plan=plan,reference='PAPER26 accuracy 20261225T133107Z_accuracy',sha256sums=sha(run/'SHA256SUMS'),outputs=['results/raw.jsonl','results/torch_cases.csv','results/jax_cases.csv']))
    save(root/'record.json',dict(experiment='PAPER27',id=run.name,status='completed',manifest=f'runs/{run.name}/manifest.json',protocol='design/protocol.md'))
    save(root/'validation.json',dict(hashes_checked=True,accuracy_rows=sum(map(len,cases.values())),cells=dict(Counter(r['phase'] for r in raw)),measured_grids=len(main),all_passed=True,prior_jax_max_abs_error_delta=cross,matching_timing_inputs=True,protocol='design/protocol.md'))
