import json, re, sys, time, subprocess, os, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import jax_paper05 as p
from jax_paper05 import gs, jax, components, gpu, accuracy, stars, math
from time import perf_counter_ns as tick
cfg=json.loads(Path('config/accuracy.json').read_text())
limit=cfg['epsilon']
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
