from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter
from statistics import median

import numpy as np
import torch
import kernels
from paper_benchmark import accuracy
from prior_cases import cases

def now():
    return datetime.now(timezone.utc).isoformat()

def errors(out, reference):
    return [float(x) for x in accuracy.error_metrics(out, reference)[:, [1, 3]].max(axis=0)]

def request(model, source, output, chunk, device):
    for block in range(0,len(source),chunk):
        sl = slice(block,block+chunk)
        output[sl].copy_(model(source[sl].to(device)))

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg = json.loads(Path("confirmation.json").read_text())
    fixture = next(f for f in accuracy.FIXTURES if f.name == "sampled_optical")
    inputs = np.concatenate(list(cases(fixture, cfg).values())).astype(np.float32)
    truth = accuracy.numeric_reference(inputs.astype(np.float64), fixture)
    audit = errors(accuracy.numeric_audit(inputs.astype(np.float64), fixture), truth)
    assert max(audit)<1e-12
    device = torch.device("cuda:0")
    free,total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(24*2**30, int(.7*free))/total)
    state = dict(start=now(), device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                 affinity=sorted(os.sched_getaffinity(0)), reference_audit=audit, gates=[], measurements=[])
    stars = torch.from_numpy(inputs[np.random.default_rng(20261118).integers(len(inputs),size=128)])
    methods = ("fft_2d","midpoint_2d")
    for resolution in (32,128,160,192,256):
        renderers = {m:kernels.prepare(m,"numeric",fixture.shape,device,torch.float32,resolution,fixture.width)
                     for m in methods}
        def fft_batch(stars):
            return kernels.prepare("fft_2d","numeric",fixture.shape,device,torch.float32,resolution,fixture.width)(stars)
        renderers["fft_2d"] = fft_batch
        for method, model in renderers.items():
            out = torch.zeros((len(inputs),*fixture.shape),dtype=torch.float32)
            request(model,torch.from_numpy(inputs),out,4,device)
            a,b = errors(out.numpy(),truth)
            state["gates"].append(dict(method=method,resolution=resolution,cases=len(inputs),
                                       peak_error=a,flux_error=b,passed=max(a,b)<=1e-5))
        plans = ((32,4),(128,4),(128,8),(128,16)) if resolution==256 else ((32,32),) if resolution==32 else ()
        for total,chunk in plans:
            out = torch.zeros((total,*fixture.shape),dtype=torch.float32)
            source = stars[:total]
            for model in renderers.values():
                for _ in range(2):
                    request(model,source,out,chunk,device)
            samples = {m:[] for m in methods}
            for rep in range(7):
                for method in (methods if rep%2==0 else methods[::-1]):
                    torch.cuda.synchronize()
                    start = perf_counter()
                    request(renderers[method],source,out,chunk,device)
                    torch.cuda.synchronize()
                    samples[method].append((perf_counter()-start)*1e6/total)
            for m in methods:
                state["measurements"].append(dict(method=m,resolution=resolution,batch=total,chunk=chunk,
                    timings_us_per_star=samples[m],median_us_per_star=median(samples[m])))
        torch.cuda.empty_cache()
        Path("results.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")
    state["end"]=now()
    Path("results.json").write_text(json.dumps(state,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
