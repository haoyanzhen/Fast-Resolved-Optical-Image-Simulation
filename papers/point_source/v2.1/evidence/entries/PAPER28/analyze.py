"""Check PAPER28 raw input identities and recover kernel and memory measurements."""
from pathlib import Path
import hashlib, sqlite3, sys, json, csv, statistics as stats
from collections import defaultdict,Counter
root=Path(__file__).resolve().parents[1]
run=root/'runs'/sys.argv[1]
out=run/'results'
prev=next(root.parent.glob('PAPER27*/runs/20261226T144341Z_a100/results'))
def read(path):
    return [json.loads(t) for t in path.read_text().splitlines()]
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def save(p,v):
    p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def table(p,rows):
    with (out/p).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def percentiles(data):
    assert len(data)==7
    a=sorted(data)
    return (.4*a[0]+.6*a[1],a[3],.6*a[5]+.4*a[6])
remote='./PAPER28'
done=(run/'SHA256SUMS').is_file()
if done:
    assert (run/'logs/exit').read_text().strip()=='0'
    for line in (run/'SHA256SUMS').read_text().splitlines():
        h,name=line.split(None,1)
        assert sha(run/name)==h,name
inputs={}
for line in (run/'logs/inputs.sha256').read_text().splitlines():
    h,name=line.split(None,1)
    p=(root/name[len(remote)+1:]) if name.startswith(remote) else (root.parents[1]/'data/gaussian_fitting'/name) if name=='psf_gaussian_fit.npy' else run/name
    assert sha(p)==h
    inputs[name]=h
for name in ('jax_render.py','spectral.py','common.py','jax_paper05.py','kernels.py','paper_benchmark/methods.py'):
    assert sha(root/'methods'/name)==sha(prev.parents[2]/'methods'/name)
cfg=json.loads((run/'config/plan.json').read_text())
periods=cfg['periods'];batches=cfg['batches']
expected={(m,b) for m in periods for b in batches}
wall={}; starhash={}
for r in read(prev/'raw.jsonl'):
    if r['phase'] not in ('scan','repeat'):continue
    m,L=r['key']
    if L!=periods[m]:continue
    b=r['batch']
    assert r['us']==stats.median([stats.median(x['samples']) for x in r['rows']])
    wall[m,b,r['phase']]=r['us']
    starhash[m,b]=r['star_sha']
measurements=read(out/'measurements.jsonl')
mem={};profile={};checks=[];jc=set()
for r in measurements:
    m,b=r['method'],r['batch']
    assert r['cpu']==[36] and r['sha']==starhash[m,b]
    assert r['indices']==sorted({0,b//2,b-1})
    assert r['fft']==(['54,54'] if m=='jax' else [26,26,3])
    if r['mode']=='profile':
        assert 'resident_check' in r and 'first_check' in r
        assert r['reps']==7
        profile[m,b]=r
    else:
        if m=='jax':
            assert r['pid'] not in jc
            jc.add(r['pid'])
            assert r['reps']==3 and r['peak_bytes']==r['after']['peak_bytes_in_use']>=r['prepared']['peak_bytes_in_use']
        else:
            assert r['reps']==7 and r['peak_bytes']==r['after']['peak']<=r['after']['peak_reserved']
        mem[m,b]=r['peak_bytes']
    for k in ('first_check','last_check','resident_check'):
        if k in r: checks.append(r[k])
assert max(max(x) for x in checks)<=cfg['epsilon']
print('profile',len(profile),'memory',len(mem))
if done:assert set(mem)==set(profile)==expected and len(measurements)==72 and len(jc)==12
ks=defaultdict(list);samples=[]
for engine in ['torch','jax']:
    db=sqlite3.connect((run/'traces'/(engine+'.sqlite')).as_uri()+'?mode=ro',uri=True)
    ranges=db.execute("SELECT start,end,text FROM NVTX_EVENTS WHERE text LIKE 'paper28:%' ORDER BY start").fetchall()
    last=0
    for start,end,name in ranges:
        tag,m,b,i=name.split(':')
        b=int(b);i=int(i)
        assert start>=last and end>start and i==len(ks[m,b])
        last=end
        native=db.execute('SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start < ? AND end > ? ORDER BY start',(end,start)).fetchall()
        assert native and all(start<=x<y<=end for x,y,s in native),name
        # Independently recompute contained durations in SQL, excluding copies.
        count,total=db.execute('SELECT COUNT(*),SUM(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start>=? AND end<=?',(start,end)).fetchone()
        assert count==len(native) and total==sum(y-x for x,y,_ in native)
        ncopy=db.execute('SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start < ? AND end > ? AND copyKind IN (1,2)',(end,start)).fetchone()[0]
        union=0;limit=start
        for x,y,_ in native:
            union+=max(0,y-max(limit,x))
            limit=max(limit,y)
        assert 0<union<=total and union<=end-start
        s=dict(method=m,batch=b,sample=i,start_ns=start,end_ns=end,kernel_count=count,streams=len(set(r[2] for r in native)),kernel_sum_ns=total,union_ns=union,overlap_ns=total-union,host_copy_count=ncopy,us_star=total/1000/b)
        samples.append(s);ks[m,b].append(s)
    db.close()
assert set(ks)==expected and len(samples)==252 and all(len(v)==7 for v in ks.values())
table('kernel_samples.csv',samples)
print('overlap samples',sum(x['overlap_ns']>0 for x in samples),'host copies',sum(x['host_copy_count'] for x in samples))
summary=[]
for m in periods:
    for b in batches:
        p10,med,p90=percentiles([x['us_star'] for x in ks[m,b]])
        repeat=wall.get((m,b,'repeat'))
        size=mem.get((m,b))
        summary.append(dict(method=m,period=periods[m],grid=periods[m]*(2 if m=='jax' else 1),batch=b,
            peak_allocated_bytes=size,peak_MiB=size/2**20 if size else None,peak_KiB_star=size/1024/b if size else None,
            kernel_p10_us_per_star=p10,kernel_median_us_per_star=med,kernel_p90_us_per_star=p90,
            kernel_count_median=stats.median(x['kernel_count'] for x in ks[m,b]),
            paper27_scan_us=wall[m,b,'scan'],paper27_repeat_us=repeat,
            kernel_over_scan_pct=med/wall[m,b,'scan']*100,kernel_over_repeat_pct=med/repeat*100 if repeat else None))
table('summary.csv',summary)
derived=[]
tail=batches[-3:]
for m in periods:
    rows=[r for r in summary if r['method']==m]
    best=min((r for r in rows if r['paper27_repeat_us']),key=lambda r:r['paper27_repeat_us'])
    assert best['batch']==16384
    print(best)
    slope=intercept=kb=source=None
    if m=='jax':
        if not all((m,b) in mem for b in tail):continue
        x,y=tail,[mem[m,b] for b in tail]
        slope,intercept=stats.linear_regression(x,y)
        check=(3*sum(a*b for a,b in zip(x,y))-sum(x)*sum(y))/(3*sum(a*a for a in x)-sum(x)**2)
        assert abs(check-slope)<1.e-7
        kb=slope/1024
        source='/'.join(map(str,tail))
    else:
        r=min(rows,key=lambda r:(r['peak_KiB_star'],r['batch']))
        kb=r['peak_KiB_star'];source=str(r['batch'])
    fall=100*(1-best['kernel_median_us_per_star']/next(r['kernel_median_us_per_star'] for r in rows if r['batch']==10000))
    derived.append(dict(method=m,table2_batch=best['batch'],table2_peak_MiB=best['peak_MiB'],table2_wall_us=best['paper27_repeat_us'],
        fig7_metric='slope' if m=='jax' else 'min_peak_per_star',fig7_batches=source,fig7_KiB_star=kb,intercept_bytes=intercept,
        kernel_us_star=best['kernel_median_us_per_star'],kernel_over_repeat_pct=best['kernel_over_repeat_pct'],kernel_decline_pct_from_10000=fall))
    print(derived[-1])
table('derived.csv',derived)
if done:
    env={r['method']:r['versions'] for r in measurements}
    sources={str(f):sha(f) for f in [prev/'raw.jsonl',prev/'timing.csv',root/'design/protocol.md',next(root.parent.glob('PAPER14*/methods/measure.py')),next(root.parent.glob('PAPER22*/methods/main/summarize.py')),next(root.parent.glob('PAPER10*/runs/*/raw/benchmark.py'))]}
    save(root/'source_manifest.json',dict(inputs=inputs,upstream=sources))
    save(run/'manifest.json',dict(id='PAPER28',run_id=run.name,status='completed',exit=0,host='shao-NF5280M6',cwd=remote,command='timeout 20m bash methods/start.sh',start=(run/'logs/start').read_text().strip(),end=(run/'logs/end').read_text().strip(),env=env,python=measurements[0]['python'],nsys=(run/'logs/nsys-version').read_text().strip(),lockfile='not collected',nvtx=(run/'logs/marker.sha256').read_text(),inputs=inputs,plan=cfg,sha256sums=sha(run/'SHA256SUMS'),outputs=['traces','results/measurements.jsonl','results/summary.csv','results/derived.csv']))
    save(root/'validation.json',dict(sha256=True,memory_cells=len(mem),jax_memory_processes=len(jc),kernel_cells=len(ks),samples=len(samples),overlap=sum(x['overlap_ns']>0 for x in samples),host_copies=sum(x['host_copy_count'] for x in samples),max_pixel=max(x[0] for x in checks),max_flux=max(x[1] for x in checks),identical_stars=True))
    save(root/'record.json',dict(id='PAPER28',status='completed',manifest='runs/'+run.name+'/manifest.json'))
