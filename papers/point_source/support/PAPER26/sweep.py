import json, re, sys, time, subprocess, os, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import jax_paper05 as p
from jax_paper05 import gs, jax, components, gpu, accuracy, stars, math
from time import perf_counter_ns as tick
cfg=json.loads(Path('config/main.json').read_text())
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
def chk(exe,d):
    out=np.asarray(exe(jax.device_put(d,gpu)))
    assert out.dtype==np.float32
    return accuracy(out,d,16,16)
def a(seed,b=256):return stars(16,16,b,np.float32,seed)
def screen(draw):
    exe,stats=compile_op(draw,256)
    for key in ['screen','holdout','confirm']:
        stats[key]=chk(exe,a(cfg[key]))
        if max(stats[key])>limit:return dict(stats,status=key+'_failed')
    edges=np.array([[x+u,y+v,10**(3*(i%3))] for x,y in [(7,7),(0,7),(15,0)] for i,(u,v) in enumerate([(0,0),(.5,.5),(.13,.73),(.91,.27),(.999999,.000001)])],np.float32)
    stats['edge']=chk(exe,np.concatenate([edges,a(cfg['confirm'],241)]))
    return dict(stats,status='pass')
def bench(draw,b,trials):
    data=a(cfg['timing'],b)
    alt=data[::-1].copy()
    exe,stats=compile_op(draw,b)
    if stats['compiled_bytes']>cfg['budget_gib']*1024**3:return dict(stats,status='skipped_memory')
    def timed(d):
        start=tick()
        arr=np.asarray(exe(jax.device_put(d,gpu)))
        return (tick()-start)/1000/b,arr
    ids=sorted({0,b//2,b-1})
    rows=[]
    for trial in range(trials):
        first,out=timed(data)
        audit=out[ids]
        del out
        timed(alt);timed(data)
        values=[timed(d)[0] for d in [alt,data,alt]]
        err=accuracy(audit,data[ids],16,16)
        rows.append(dict(first=first,samples=values,errors=err))
        if max(err)>limit:return dict(stats,status='accuracy_failed',rows=rows)
    return dict(stats,status='ok',rows=rows,us_star=float(np.median([np.median(r['samples']) for r in rows])))
log(phase='env',meta=p.meta,python=sys.version,device=os.environ['CUDA_VISIBLE_DEVICES'])
accepted=[]
for s in cfg['fine']:
    for n in cfg['grids']:
        if 0<n<16*s:continue
        key=dict(phase='accuracy',s=s,grid=n)
        try:
            r=screen(make(s,n))
            log(**key,**r)
            if r['status']=='pass':accepted.append((s,n))
        except Exception as e:log(**key,status='error',error=repr(e)[:1500])
        jax.clear_caches()
if not accepted:raise RuntimeError('no certified configurations')
for s,n in sorted(accepted,key=lambda x:x!=(2,128)):
    draw=make(s,n)
    rows={}
    for phase in ['scan','repeat']:
        if phase=='scan':batches=cfg['batches']
        else:
            if not rows:break
            vals=sorted(rows)
            ix=vals.index(min(rows,key=rows.get))
            batches=vals[max(0,ix-1):ix+2]
        for b in batches:
            key=dict(s=s,grid=n,phase=phase,batch=b)
            try:
                r=bench(draw,b,3 if phase=='scan' else 5)
                log(**key,**r)
                if phase=='scan' and r['status']=='ok':rows[b]=r['us_star']
            except Exception as e:log(**key,status='error',error=repr(e)[:1500])
        jax.clear_caches()
    log(phase='summary',s=s,grid=n,best=min(rows.items(),key=lambda x:x[1]) if rows else None)
log(phase='done')
