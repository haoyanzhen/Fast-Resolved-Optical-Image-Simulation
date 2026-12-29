import json, re, sys, time, subprocess, os, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import jax_paper05 as p
from jax_paper05 import gs, jax, components, gpu, accuracy, stars, math
from time import perf_counter_ns as tick
cfg=json.loads(Path('config/accuracy.json').read_text())
limit=cfg['epsilon']
def log(**row):
    row['utc']=datetime.now(timezone.utc).isoformat()
    with open('results/records.jsonl','a') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
    print(row.get('phase'),row.get('s'),row.get('grid'),row.get('status'),row.get('best'),row.get('error','')[:150],flush=True)
def make(s,n):
    if n==0: params=gs.GSParams()
    else:
        kv={} if n<0 else dict(minimum_fft_size=n,maximum_fft_size=n)
        params=gs.GSParams(**kv,folding_threshold=1e-5,maxk_threshold=1e-5,kvalue_accuracy=1e-7,
                           xvalue_accuracy=1e-7,realspace_relerr=1e-7,realspace_abserr=1e-9)
    profiles=[]
    for weight,dx,dy,sx,sy in components:
        obj=gs.Gaussian(sigma=math.sqrt(sx*sy),flux=weight,gsparams=params)
        obj=obj.shear(q=min(sx,sy)/max(sx,sy),beta=(90 if sy>sx else 0)*gs.degrees)
        profiles.append(obj.shift(dx,dy))
    profile=gs.Add(profiles).withGSParams(params)
    def one(star):
        x,y,f=star
        img=profile.withFlux(f).drawImage(nx=16*s,ny=16*s,scale=1/s,dtype=np.float32,
            method="fft",offset=gs.PositionD((x-8)*s,(y-8)*s),use_true_center=True).array
        return img.reshape(16,s,16,s).sum(axis=(1,3)) if s>1 else img
    return jax.jit(jax.vmap(one))

def compile_op(draw,b):
    t=tick()
    lowered=draw.lower(jax.ShapeDtypeStruct((b,3),np.float32))
    exe=lowered.compile()
    ms=(tick()-t)*1e-6
    hlo=exe.as_text() or ''
    lengths=sorted(set(re.findall(r'fft_length=\{([0-9, ]+)\}',hlo)))
    if not lengths: raise RuntimeError('No compiled grid: '+str([x[:250] for x in hlo.splitlines() if 'fft_type' in x][:3]))
    stat=exe.memory_analysis()
    size=sum(int(getattr(stat,k)) for k in ('temp_size_in_bytes','output_size_in_bytes','argument_size_in_bytes'))
    return exe,dict(compile_ms=ms,fft=lengths,compiled_bytes=size)
from itertools import product
from scipy.special import ndtr
import csv
q=json.loads(Path("config/p11.json").read_text())
iden=json.loads(Path("config/identities.json").read_text())
anchors=[(7,7),(0,7),(15,0)]
flux=q['flux_levels']
rng=np.random.default_rng(q['holdout_seed'])
groups={}
for name in ['screen','holdout']:
    groups[name]=np.array([(x+u,y+v,flux[i%3]) for x,y in anchors for i,(u,v) in enumerate(q['screen_phases_xy'] if name=='screen' else rng.random((8,2)))])
full=[]
for x,y in anchors:
    full.extend((x+u,y+v,flux[i%3]) for i,(u,v) in enumerate(product(np.arange(8)/8,repeat=2)))
    full.extend((x+u,y+v,1e6) for u,v in [(1e-6,.999999),(.999999,1e-6)])
    full.extend((x+u,y+v,f) for u,v in [(0.,0.),(.5,.5)] for f in flux)
full.extend((7+u,7+v,1e3) for u,v in np.random.default_rng(cfg['full_seed']).uniform(size=(16,2)))
groups['full']=np.array(full)
for k,d in groups.items(): assert hashlib.sha256(d.astype('<f8').tobytes()).hexdigest()==iden['sets'][k]['digest']
for key in ('screen26','holdout26','confirm26'):groups[key]=stars(16,16,256,np.float32,cfg[key])
groups['edge26']=np.array([(x+u,y+v,flux[i%3]) for i,(u,v) in enumerate(q['screen_phases_xy']) for x,y in anchors],np.float32)
d=np.concatenate(list(groups.values())).astype('float64')
assert d.shape==(1054,3)
keys=[(name,i) for name,cat in groups.items() for i in range(len(cat))]
def ref(gl=False):
    x,y,f=d.T
    out=np.zeros((len(d),16,16))
    nodes,weights=np.polynomial.legendre.leggauss(24)
    def axis(c,s):
        if not gl:return np.diff(ndtr((np.arange(17)-c[:,None])/s),axis=1)
        w=(np.arange(16)[:,None]+(nodes+1)/2-c[:,None,None])/s
        return (np.exp(-.5*w*w)@(weights/2))/(np.sqrt(2*np.pi)*s)
    for weight,dx,dy,sx,sy in components:
        out+=weight*axis(y+dy,sy)[:,:,None]*axis(x+dx,sx)[:,None,:]
    return out*f[:,None,None]
reference=ref()
def errs(out):
    diff=out-reference
    return np.stack([np.abs(diff).max((1,2))/reference.max((1,2)),np.abs(diff.sum((1,2)))/reference.sum((1,2))],1)
audit=errs(ref(True)).max(0)
assert audit.max()<=1e-12
log(phase='env',meta=p.meta,python=sys.version,device=os.environ['CUDA_VISIBLE_DEVICES'],audit=audit.tolist(),count={k:len(x) for k,x in groups.items()})
grid=[(2,n) for n in (50,52,54,56,64,128)]+[(3,76),(3,78),(3,80),(4,100),(4,102),(4,104)]
for k,vals in cfg['grid_ranges'].items():grid.extend((int(k),n) for n in range(vals[0],vals[1]+1,2))
for k,vals in cfg['extra'].items():grid.extend((int(k),n) for n in vals)
with open('results/cases.csv','x') as f:
    w=csv.writer(f)
    w.writerow(['s','grid','suite','case','peak','flux','pass'])
    for s,n in dict.fromkeys(grid):
        key=dict(phase='accuracy',s=s,grid=n)
        try:
            exe,stats=compile_op(make(s,n),len(d))
            assert stats['fft']==[f'{n},{n}'] and stats['compiled_bytes']<cfg['budget_gib']*1024**3
            val=np.asarray(exe(jax.device_put(d.astype('float32'),gpu)))
            assert val.dtype==np.float32 and val.shape==reference.shape and np.isfinite(val).all()
            e=errs(val)
            w.writerows([s,n,g,i,float(a),float(b),int(max(a,b)<=limit)] for (g,i),(a,b) in zip(keys,e))
            f.flush()
            ix=np.argmax(e,axis=0)
            log(**key,**stats,status='pass' if e.max()<=limit else 'fail',fails=int((e.max(1)>limit).sum()),best=e.max(0).tolist(),worst=[dict(group=keys[j],xyf=d[j].tolist()) for j in ix])
            del exe
        except Exception as ex:log(**key,status='error',error=repr(ex)[:1000])
        jax.clear_caches()
log(phase='done')
