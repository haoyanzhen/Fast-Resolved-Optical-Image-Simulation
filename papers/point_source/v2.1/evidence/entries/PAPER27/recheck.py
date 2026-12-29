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
    return fn,dict(grid=model.grid,address=output.data_ptr())
def host(x):return x if jax_mode else torch.from_numpy(x)
valid=[]
import resource
def address_info(addr):
    for line in Path('/proc/self/maps').read_text().splitlines():
        lo,hi=line.split()[0].split('-')
        if int(lo,16)<=addr<int(hi,16):
            for item in Path('/proc/self/numa_maps').read_text().splitlines():
                if item.split()[0]==lo:
                    return [s for s in item.split()[1:] if s.startswith(('N0=','N1=','kernelpagesize_kB='))]
    return []
active=[(m,L) for L in plan['periods'] for m in methods]
def test(r,b):
    data=stars(16,16,b,np.float32,plan['seed'])
    h,alt=host(data),host(data[::-1].copy())
    ids=[0,b//2,b-1]
    keys=active[r%10:]+active[:r%10]
    ops={k:build(k,b) for k in keys}
    rows={k:[] for k in keys}
    for t in range(3):
        for k in keys[t:]+keys[:t]:
            fn=ops[k][0]
            err=accuracy(fn(h)[ids].numpy(),data[ids],16,16)
            assert max(err)<=1.e-5
            fn(h);fn(alt)
            samples=[]
            faults=resource.getrusage(resource.RUSAGE_SELF).ru_minflt
            for i in range(7):
                start=tick()
                out=fn((h,alt)[i%2])
                samples.append((tick()-start)/1e3/b)
                del out
            faults=resource.getrusage(resource.RUSAGE_SELF).ru_minflt-faults
            rows[k].append(dict(samples=samples,faults=faults,errors=err))
    for k in keys:
        addr=ops[k][1]['address']
        log('recheck',round=r,key=k,batch=b,rows=rows[k],us=float(np.median([np.median(x['samples']) for x in rows[k]])),numa=address_info(addr),alignment=addr%(2**21))
bs=[10000,12288,16384]
for r in range(12):
    for b in bs[r%3:]+bs[:r%3]:test(r,b)
log('done')
