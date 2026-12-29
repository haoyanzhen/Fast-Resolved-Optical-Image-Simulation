"""A100 JAX-GalSim FFT supplement to the PAPER01 native three-Gaussian benchmark."""
import hashlib
import importlib.metadata as md
import json
import math
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax_galsim as gs
import numpy as np
from scipy.special import ndtr

jax.config.update("jax_enable_x64", True)
gpu, = jax.devices("gpu")
fit_file = Path("psf_gaussian_fit.npy")
assert hashlib.sha256(fit_file.read_bytes()).hexdigest() == "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0"
fit = np.load(fit_file).reshape(3, 5)
components = [(a*sx*sy / sum(r[0]*r[3]*r[4] for r in fit), x-128.5, y-128.5, sx, sy)
              for a,x,y,sx,sy in fit]
meta = dict(device=str(gpu), gpu=gpu.device_kind, packages={k: md.version(k) for k in
            ("jax","jaxlib","jax-galsim","galsim","jax-cuda12-plugin")}, rows=[])
def stars(h,w,b,dtype,seed=20261118):
    p=np.random.default_rng(seed).random((b,3))
    return np.column_stack((w/2+p[:,0]-.5,h/2+p[:,1]-.5,10**(2+3*p[:,2]))).astype(dtype)

def build(h,w,dtype,s):
    n=max(128,2**math.ceil(math.log2(max(h,w)*s+16)))
    params=gs.GSParams(minimum_fft_size=n,maximum_fft_size=n,folding_threshold=1e-5,
                       maxk_threshold=1e-5,kvalue_accuracy=1e-7,xvalue_accuracy=1e-7,
                       realspace_relerr=1e-7,realspace_abserr=1e-9)
    profiles=[]
    for weight,dx,dy,sx,sy in components:
        obj=gs.Gaussian(sigma=math.sqrt(sx*sy),flux=weight,gsparams=params)
        obj=obj.shear(q=min(sx,sy)/max(sx,sy),beta=(90 if sy>sx else 0)*gs.degrees)
        profiles.append(obj.shift(dx,dy))
    profile=gs.Add(profiles).withGSParams(params)
    def one(star):
        x,y,f=star
        img=profile.withFlux(f).drawImage(nx=w*s,ny=h*s,scale=1/s,dtype=dtype,
            method="fft",offset=gs.PositionD((x-w/2)*s,(y-h/2)*s),use_true_center=True).array
        return img.reshape(h,s,w,s).sum(axis=(1,3)) if s>1 else img
    return jax.jit(jax.vmap(one)),n

def accuracy(actual,data,h,w):
    x,y,f=data.astype("float64").T
    ref=np.zeros((len(x),h,w))
    for wt,dx,dy,sx,sy in components:
        px=np.diff(ndtr((np.arange(w+1)-x[:,None]-dx)/sx))
        py=np.diff(ndtr((np.arange(h+1)-y[:,None]-dy)/sy))
        ref+=wt*f[:,None,None]*py[:,:,None]*px[:,None,:]
    assert actual.shape==ref.shape and np.isfinite(actual).all()
    d=actual-ref
    return [float(np.max(abs(d).max((1,2))/ref.max((1,2)))),
            float(np.max(abs(d.sum((1,2)))/ref.sum((1,2))))]

def check(s,seed):
    data=stars(16,16,256,np.float32,seed)
    op,_=build(16,16,np.float32,s)
    return accuracy(np.asarray(op(data)),data,16,16)

def run(mode,dtype,h,w,b,s):
    op,n=build(h,w,dtype,s)
    data=stars(h,w,b,dtype)
    row=dict(mode=mode,dtype=np.dtype(dtype).name,h=h,w=w,b=b,fft_size=n,subpixels=s)
    device_data=jax.device_put(data,gpu).block_until_ready()
    start=time.perf_counter()
    exe=op.lower(device_data).compile()
    row["compile_s"]=time.perf_counter()-start
    stat=exe.memory_analysis()
    row["compiled_bytes"]={k:int(getattr(stat,k)) for k in
                          ("temp_size_in_bytes","output_size_in_bytes","argument_size_in_bytes")}
    if sum(row["compiled_bytes"].values())>38*1024**3:
        return dict(row,status="skipped_memory_estimate")
    start=time.perf_counter()
    first=exe(device_data).block_until_ready()
    row["first_resident_ms"]=(time.perf_counter()-start)*1e3
    count=min(b,16 if mode=="matched" else 3)
    row["errors"]=accuracy(np.asarray(first[:count]),data[:count],h,w)
    del first
    if mode=="matched" and max(row["errors"])>1e-5:
        return dict(row,status="failed_accuracy")
    wall=[]; resident=[]
    for i in range(14):
        start=time.perf_counter()
        output=np.asarray(exe(jax.device_put(data,gpu)))
        dt=(time.perf_counter()-start)*1000
        del output
        start=time.perf_counter()
        exe(device_data).block_until_ready()
        dr=(time.perf_counter()-start)*1000
        if i>=5:
            wall.append(dt)
            resident.append(dr)
    return dict(row,status="ok",wall_ms=wall,resident_ms=resident)

def save():
    Path("results.json").write_text(json.dumps(meta,indent=2))
if __name__=="__main__":
    meta["screen"]={}
    selected=None
    for s in (1,2,3,4):
        err=check(s,71703)
        meta["screen"][s]=err
        print("screen",s,err,flush=True)
        if max(err)<=1e-5:
            selected=s
            break
    meta["matched_subpixels"]=selected
    if selected:
        meta["holdout"]=check(selected,51397)
        if max(meta["holdout"])>1e-5:
            selected=None
    plan=[("fixed",np.float64,16,16,b,1) for b in (1,8,32,128,512,1000,2500,5000,10000,20000)]
    plan.extend(("shape",np.float64,h,w,b,1) for h,w in
                [(16,32),(32,16),(32,32),(32,64),(64,64),(128,128)] for b in (32,1000))
    if selected:
        plan.extend(("matched",np.float32,16,16,b,selected) for b in (1,32,128,512,1000,2500,5000))
    save()
    for args in plan:
        row=run(*args)
        meta["rows"].append(row)
        print(args,row["status"],flush=True)
        save()
        jax.clear_caches()
