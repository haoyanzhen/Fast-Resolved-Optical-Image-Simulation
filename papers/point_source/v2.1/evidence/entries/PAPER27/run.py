from common import np, cfg, keys, d, reference, errs, audit, accuracy, stars, json, Path, hashlib, components, csv
import os, sys, scipy
from datetime import datetime, timezone
from time import perf_counter_ns as tick
plan=json.loads(Path('config/plan.json').read_text())
engine=sys.argv[1]
jax_mode=engine=='jax'
def digest(arr):return hashlib.sha256(arr.tobytes()).hexdigest()
def log(phase,**kw):
    kw.update(phase=phase,engine=engine,utc=datetime.now(timezone.utc).isoformat())
    with open('results/raw.jsonl','a') as f:f.write(json.dumps(kw,allow_nan=False)+'\n')
    print(phase,engine,kw.get('key'),kw.get('batch'),kw.get('maxima'),kw.get('us'),flush=True)
if jax_mode:
    from jax_render import jax,gpu,make,compile_op,p
    versions=p.meta
    methods=['jax']
else:
    import torch, spectral
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(plan['torch_gib']*1024**3/torch.cuda.mem_get_info()[1])
    assert np.allclose(components,spectral.base.gaussian_components('project_triple_gaussian',1.5),rtol=1e-15,atol=0)
    versions=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    methods=['fft_xy','fft_2d']
log('environment',versions=versions,python=sys.version,numpy=np.__version__,scipy=scipy.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],audit=audit.tolist(),input_sha=digest(d),reference_sha=digest(reference))
def build(key,b):
    method,L=key
    if jax_mode:
        exe,st=compile_op(make(2,2*L),b)
        assert st['fft']==[f'{2*L},{2*L}'] and st['compiled_bytes']<=plan['jax_gib']*1024**3
        def fn(h):return np.asarray(exe(jax.device_put(h,gpu)))
        return fn,st
    model=spectral.prepare(method,'project_triple_gaussian',(16,16),'cuda',torch.float32,subdivisions=3,period=L)
    assert model.grid==(L,L,3)
    output=torch.zeros((b,16,16),dtype=torch.float32)
    def fn(h):return output.copy_(model(h.to('cuda')))
    return fn,dict(grid=model.grid)
def host(x):return x if jax_mode else torch.from_numpy(x)
valid=[]
with open('results/'+engine+'_cases.csv','x') as f:
    w=csv.writer(f)
    w.writerow(['method','period','suite','case','peak','flux','pass'])
    for L in plan['periods']:
        for method in methods:
            key=method,L
            fn,stats=build(key,len(d))
            arr=np.asarray(fn(host(d.astype('float32'))))
            assert arr.shape==reference.shape and arr.dtype==np.float32 and np.isfinite(arr).all()
            e=errs(arr)
            w.writerows([method,L,g,i,float(a),float(b),int(max(a,b)<=plan['limit'])] for (g,i),(a,b) in zip(keys,e))
            f.flush()
            count=int((e.max(axis=1)<=plan['limit']).sum())
            log('accuracy',key=key,stats=stats,maxima=e.max(0).tolist(),passed=count)
            if count==len(e):valid.append(key)
            del fn,arr
if jax_mode:jax.clear_caches()
def measure(phase,active,b):
    data=stars(16,16,b,np.float32,plan['seed'])
    h,alt=host(data),host(data[::-1].copy())
    ids=sorted({0,b//2,b-1})
    operators={k:build(k,b) for k in active}
    results={k:[] for k in active}
    for t in range(plan[phase][engine+'_trials']):
        order=active[t%len(active):]+active[:t%len(active)]
        for k in order:
            fn=operators[k][0]
            first=fn(h)
            chk=accuracy(np.asarray(first)[ids],data[ids],16,16)
            del first
            assert max(chk)<=plan['limit']
            inputs=(alt,h) if jax_mode else (h,alt)
            for i in range(2):fn(inputs[i])
            samples=[]
            for i in range(plan[engine+'_samples']):
                start=tick()
                out=fn(inputs[i%2])
                samples.append((tick()-start)/1e3/b)
                del out
            results[k].append(dict(samples=samples,errors=chk))
    values={}
    for k,rows in results.items():
        values[k]=float(np.median([np.median(r['samples']) for r in rows]))
        log(phase,key=k,batch=b,us=values[k],stats=operators[k][1],star_sha=digest(data),rows=rows)
    return values
batches=plan['batches']
chosen={k:{} for k in valid}
for i,b in enumerate(batches):
    if not valid:break
    j=i%len(valid)
    for k,x in measure('scan',valid[j:]+valid[:j],b).items():chosen[k][b]=x
    if jax_mode:jax.clear_caches()
retest={}
for k,row in chosen.items():
    ix=batches.index(min(row,key=row.get))
    start=min(max(ix-1,0),len(batches)-3)
    retest[k]=batches[start:start+3]
for b in reversed(batches):
    active=[k for k in reversed(valid) if b in retest[k]]
    if active:measure('repeat',active,b)
    if jax_mode:jax.clear_caches()
log('done')
