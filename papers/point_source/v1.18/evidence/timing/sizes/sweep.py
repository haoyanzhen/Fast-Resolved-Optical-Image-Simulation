"""PAPER20 stamp-size sweep at fixed submitted star count."""
import argparse
from collections import defaultdict
from hashlib import sha256
import importlib.metadata
import json
import math
import os
from pathlib import Path
from platform import node
import resource
from time import perf_counter
import traceback

import numpy as np
from scipy.special import ndtr

BATCH = 16384
SIDES = (16, 32, 64, 128)
SEED = 20261118
GIB = 2**30
FIT = "project_triple_gaussian"
HASH = "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0"
METHODS = ("fft_2d", "fft_xy", "midpoint_xy", "taylor", "taylor_separable", "erf", "midpoint_2d")


def star_list(side):
    phase = np.random.default_rng(SEED).random((BATCH, 3))
    return np.column_stack((side/2+phase[:,0]-.5, side/2+phase[:,1]-.5, 10**(2+3*phase[:,2]))).astype(np.float32)


def reference(stars, side):
    fit = np.load("psf_gaussian_fit.npy").reshape((3, 5))
    x,y,f = stars.astype(np.float64).T
    grid = np.arange(side+1)
    total = sum(a*sx*sy for a,_,_,sx,sy in fit)
    expected = np.zeros((len(stars), side, side))
    for a,dx,dy,sx,sy in fit:
        gx = np.diff(ndtr((grid-x[:,None]-(dx-128.5))/sx))
        gy = np.diff(ndtr((grid-y[:,None]-(dy-128.5))/sy))
        expected += (a*sx*sy/total) * f[:,None,None] * gy[:,:,None]*gx[:,None,:]
    return expected


def divisors_at_most(total, capacity):
    return min(total, 2**(max(1, int(capacity)).bit_length()-1))


def torch_arm(torch, backend, method, side):
    import kernels
    import spectral
    from paper_benchmark import methods as base
    dtype = torch.float32
    device = torch.device("cuda:0" if backend == "cuda" else "cpu")
    limit = (20 if backend=="cuda" else 2)*GIB
    if method.startswith("fft_"):
        render = spectral.prepare(method, FIT, (side,side), device, dtype)
        period,_,bandwidth = render.grid
        cost = ((period*bandwidth)**2*8*3 if method=="fft_2d" else side**2*4*4+period*bandwidth*8*12)
        config = dict(period=period, frequency_cutoff=bandwidth/2)
    elif method.startswith("midpoint"):
        subdivisions = 128
        render = kernels.prepare(method,FIT,(side,side),device,dtype,subdivisions)
        cost = (side**2 * subdivisions**2 * 4*8 if method=="midpoint_2d"
                else 2*side*subdivisions*4*8 + side**2*4*4)
        config = dict(samples_per_axis=subdivisions)
    else:
        n = 5 if method.startswith("taylor") else None
        render = base.prepare(method,FIT,(side,side),device,dtype,oversample=n,order=4)
        cost = side**2*4*(25*12 if method=="taylor" else 6)+2*side*5*4*8
        config = dict(subcells_per_axis=5, order=4) if n else {}
    chunk = divisors_at_most(BATCH,limit//cost)
    if method=="midpoint_2d":
        # Slow 2D midpoint probes need only 4 stars to estimate total work.
        probe_chunk = min(4, chunk)
    else:
        probe_chunk = chunk
    def call(source, out, start, size):
        in_tensor = torch.from_numpy(source[start:start+size])
        result = render(in_tensor.to(device))
        torch.from_numpy(out[start:start+size]).copy_(result)
    return config, chunk, probe_chunk, call


def jax_arm(backend, side):
    import jax
    import jax_paper10 as prior
    target = jax.devices("gpu" if backend=="cuda" else "cpu")[0]
    model,n = prior.build(side,side,np.float32,2)
    limit = (14 if backend=="cuda" else 1)*GIB
    chunk = divisors_at_most(BATCH, limit//(n*n*32))
    while chunk > 0:
        compiled = model.lower(jax.ShapeDtypeStruct((chunk,3),np.float32)).compile()
        info = compiled.memory_analysis()
        memory = info.temp_size_in_bytes+info.output_size_in_bytes+info.argument_size_in_bytes
        if memory <= limit:
            break
        chunk //= 2
    if not chunk:
        raise RuntimeError("compiled JAX working set exceeds budget")
    def call(source,out,start,size):
        assert size == chunk
        result = compiled(jax.device_put(source[start:start+size], target))
        np.copyto(out[start:start+size], np.asarray(result))
    return dict(fft_grid=n, subpixels=2, compiled_buffer_bytes=memory), chunk, chunk, call


def galsim_arm(method, side):
    import galsim
    fit = np.load("psf_gaussian_fit.npy").reshape((3, 5))
    total = sum(a*sx*sy for a,_,_,sx,sy in fit)
    gsparams=galsim.GSParams(folding_threshold=1e-5,maxk_threshold=1e-5,kvalue_accuracy=1e-7,
                            xvalue_accuracy=1e-7,realspace_relerr=1e-7,realspace_abserr=1e-9,maximum_fft_size=8192)
    profiles = []
    for a,dx,dy,sx,sy in fit:
        g = galsim.Gaussian(sigma=math.sqrt(sx*sy),flux=a*sx*sy/total,gsparams=gsparams)
        if sx!=sy:
            g = g.shear(q=min(sx,sy)/max(sx,sy),beta=(90 if sy>sx else 0)*galsim.degrees)
        profiles.append(g.shift(dx-128.5,dy-128.5))
    profile = galsim.Add(profiles)
    def call(source, out, start, size):
        for i,(x,y,f) in enumerate(source[start:start+size],start):
            img=galsim.Image(out[i],scale=1)
            profile.withFlux(float(f)).drawImage(image=img,method="fft" if method=="galsim_fft" else "real_space",
                        offset=(float(x)-side/2,float(y)-side/2),use_true_center=True)
    return {}, 1, 12, call


def measure(backend,engine,method,side,torch):
    row = dict(backend=backend,method=method,side=side,batch=BATCH,dtype="float32")
    if method=="midpoint_2d" and side>=64:
        return dict(row,status="budget",reason="subpixel work exceeds predefined 2D midpoint limit at this stamp size")
    if engine=="torch":
        config, chunk, probe_chunk, call = torch_arm(torch,backend,method,side)
    elif engine=="jax":
        config, chunk, probe_chunk, call = jax_arm(backend,side)
    else:
        config, chunk, probe_chunk, call = galsim_arm(method,side)
    row.update(chunk=chunk,chunks=BATCH//chunk,config=config)
    source=star_list(side)
    # Estimate full batch time before reserving the full output to avoid oversized tests.
    probe=np.zeros((probe_chunk,side,side),np.float32)
    for _ in range(2):
        call(source,probe,0,probe_chunk)
    start=perf_counter()
    call(source,probe,0,probe_chunk)
    predicted=(perf_counter()-start)*BATCH/probe_chunk
    row["projected_wall_s"]=predicted
    cap = 24 if method in ("galsim_fft","midpoint_2d") else 12
    if predicted>cap:
        return dict(row,status="budget",reason=f"projected full-batch wall time exceeds {cap} s per repetition")

    out=np.empty((BATCH,side,side),np.float32)
    out.fill(0)
    host_inputs=(source, source[::-1].copy())
    if backend=="cuda" and engine=="torch":
        torch.cuda.reset_peak_memory_stats()
    def request(input):
        if engine=="galsim":
            call(input,out,0,BATCH)
        else:
            for block in range(0,BATCH,chunk):
                call(input,out,block,chunk)
    request(source)
    ids=np.unique(np.linspace(0,BATCH-1,17,dtype=int))
    actual=out[ids].astype(np.float64)
    expected=reference(source[ids],side)
    residual=actual-expected
    assert np.isfinite(actual).all()
    peak=float(np.max(np.max(np.abs(residual),axis=(1,2))/np.max(expected,axis=(1,2))))
    flux=float(np.max(np.abs(residual.sum(axis=(1,2)))/expected.sum(axis=(1,2))))
    row.update(peak_error=peak,flux_error=flux,validation_stars=len(ids))
    if max(peak,flux)>1e-5:
        return dict(row,status="accuracy",reason="full-batch representative sources fail common gate")
    if predicted<=1.25:
        request(host_inputs[1])
    timings=[]
    for i in range(7 if predicted<=1.25 else 3):
        start=perf_counter()
        request(host_inputs[i%2])
        timings.append((perf_counter()-start)*1e3)
    row.update(status="ok",wall_ms=timings,warmups=2 if predicted<=1.25 else 1)
    if backend=="cuda" and engine=="torch":
        row["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
        row["peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
    else:
        row["peak_process_rss_bytes_highwater"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if backend=="cuda":
            import jax
            row["peak_allocated_bytes"]=(jax.devices("gpu")[0].memory_stats() or {}).get("peak_bytes_in_use")
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend",choices=("cpu","cuda"))
    parser.add_argument("engine",choices=("torch","jax","galsim"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--side",type=int,choices=SIDES)
    parser.add_argument("--method")
    args=parser.parse_args()
    assert sha256(Path("psf_gaussian_fit.npy").read_bytes()).hexdigest()==HASH
    kinds={"torch":METHODS,"jax":("jax",),"galsim":("galsim_fft","galsim_real")}
    assert args.method is None or args.method in kinds[args.engine]
    assert args.backend=="cpu" or args.engine!="galsim"
    version={}
    torch=None
    if args.engine=="torch":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if args.backend=="cuda":
            free,total=torch.cuda.mem_get_info()
            torch.cuda.set_per_process_memory_fraction(min(45*GIB,int(.76*free))/total)
        version["torch"]=torch.__version__
    else:
        version[args.engine]=importlib.metadata.version("jax-galsim" if args.engine=="jax" else "galsim")
    output=dict(host=node(),affinity=sorted(os.sched_getaffinity(0)),version=version,seed=SEED,fit_sha256=HASH,rows=[])
    def flush():
        draft=args.output.with_suffix(".tmp")
        draft.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
        draft.replace(args.output)
    import contextlib
    with torch.inference_mode() if torch else contextlib.nullcontext():
        for method in ([args.method] if args.method else kinds[args.engine]):
            for side in ([args.side] if args.side else SIDES):
                try:
                    row=measure(args.backend,args.engine,method,side,torch)
                except (RuntimeError,MemoryError) as e:
                    row=dict(backend=args.backend,method=method,side=side,batch=BATCH,status="error",
                             reason=str(e),traceback=traceback.format_exc())
                output["rows"].append(row)
                print(json.dumps(row),flush=True)
                flush()
                if args.engine=="torch" and args.backend=="cuda":
                    torch.cuda.empty_cache()
                elif args.engine=="jax":
                    import jax
                    jax.clear_caches()
    output["complete"]=True
    flush()


if __name__=="__main__":
    main()
