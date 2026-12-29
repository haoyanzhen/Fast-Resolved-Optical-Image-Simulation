"""Independent throughput and cumulative payback runs for one 2048^2 phase bank."""
import argparse
import csv
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from archiver import SEED, SHAPE, prepare, query

N = 2048
M = N*N
ORDER = (1024, 2048, 4096, 8192, 16384, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1)
FIELDS = ['batch','templates','build_us_star','lookup_us_star','direct_us_star',
          'prediction_ratio','approx_b_eq_d_ratio','observed_lower_ratio','observed_upper_ratio',
          'cross_resolution_ratio','lower_stars','upper_stars','resolution_stars',
          'measured_status','max_tested_stars','prediction_build_s','observed_build_s']


def dump(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write('\n')
    os.replace(tmp, path)


def sync():
    torch.cuda.synchronize()


def elapsed_calls(fn, reps):
    sync()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    sync()
    return time.perf_counter()-t


def catalogue(device):
    rng = np.random.default_rng(SEED)
    lin = np.arange(65)/65
    x,y = np.meshgrid(lin,lin,indexing='xy')
    history = np.concatenate((np.column_stack((x.ravel(),y.ravel())),rng.random((8192,2)),
                              [[.5,.5],[.5,0.],[0.,.5],[0.,0.]]))
    # Prepend new rows so PAPER03's last-1024 catalogue is exactly preserved.
    phases = np.vstack((rng.random((16384-len(history),2)),history))
    return torch.as_tensor(np.column_stack((phases+8,np.ones(len(phases)))),dtype=torch.float32,device=device)


def positions(device):
    phase = (torch.arange(N,device=device,dtype=torch.float32)+0.5)/N
    y,x = torch.meshgrid(phase,phase,indexing='ij')
    return torch.stack((x.flatten()+8,y.flatten()+8,torch.ones_like(x.flatten())),dim=1)


def build(render, batch, device):
    sync()
    t=time.perf_counter()
    stars=positions(device)
    bank=torch.empty((M,*SHAPE),device=device,dtype=torch.float32)
    for i in range(0,M,batch):
        bank[i:i+batch]=render(stars[i:i+batch])
    sync()
    return bank,time.perf_counter()-t


def paired_rates(render,bank,stars):
    direct=lambda:render(stars)
    lookup=lambda:query(bank,N,stars)
    for fn in (direct,lookup):
        elapsed_calls(fn,32)
    ds,qs=[],[]
    for i in range(11):
        pair=((direct,ds),(lookup,qs)) if i%2==0 else ((lookup,qs),(direct,ds))
        for fn, store in pair:
            store.append(elapsed_calls(fn,10)/10)
    return ds,qs


def cumulative(render,bank,stars,setup_s,prediction,checkpoint):
    """At each workload, both pipelines have actually executed every requested batch."""
    b=len(stars)
    calc=lambda:render(stars)
    lookup=lambda:query(bank,N,stars)
    d=q=0.
    count=0
    records=[]
    # Positive estimated savings motivate a bounded search of up to four predicted
    # crossing workloads, capped at eight banks. A nonpositive estimate is still
    # tested to eight banks, with the conclusion limited to that observed range.
    target=prediction if prediction is not None else 2.
    cap=math.ceil(M*min(8.,max(2.,4*target))/b)
    # Blocks are 1% of the predicted crossing, rounded to actual integral calls.
    step=max(1,math.ceil(M*min(4.,target)*.01/b))
    while count<cap:
        size=min(step,cap-count)
        if len(records)%2==0:
            dd=elapsed_calls(calc,size)
            qq=elapsed_calls(lookup,size)
        else:
            qq=elapsed_calls(lookup,size)
            dd=elapsed_calls(calc,size)
        count+=size
        d+=dd
        q+=qq
        records.append(dict(calls=count,stars=count*b,direct_s=d,lookup_s=q,archive_total_s=setup_s+q,
                            direct_block_s=dd,lookup_block_s=qq))
        if len(records)%10==0:
            dump(checkpoint,{'records':records,'observed_build_s':setup_s,'batch':b})
        if d>=setup_s+q:
            break
    crossed=d>=setup_s+q
    lower=records[-2]['stars'] if crossed and len(records)>1 else (0 if crossed else None)
    upper=count*b if crossed else None
    return records,lower,upper


@torch.inference_mode()
def run_batch(b,out):
    torch.set_num_threads(1)
    device=torch.device('cuda')
    free,total=torch.cuda.mem_get_info()
    if free<6*1024**3:
        raise RuntimeError(f'Insufficient free memory at startup: {free}')
    # A hard process cap below the available shared-device budget.
    torch.cuda.set_per_process_memory_fraction(5.6*1024**3/total)
    render=prepare('erf','project_triple_gaussian',SHAPE,device,torch.float32)
    stars=catalogue(device)[-b:]
    elapsed_calls(lambda:render(stars),40)
    # Warm the low-level lookup and indexed assignment without allocating a second bank.
    scratch=torch.empty((16384,*SHAPE),device=device)
    elapsed_calls(lambda:scratch[:b].copy_(render(stars)),16)
    elapsed_calls(lambda:query(scratch,128,stars),32)
    del scratch
    # Prime the allocator with one complete real build; never hold two banks.
    # A fast warm-up batch makes this identical for all measured batch sizes.
    warm_bank,_=build(render,16384,device)
    del warm_bank
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    bank,build_s=build(render,b,device)
    direct_samples,lookup_samples=paired_rates(render,bank,stars)
    ds=statistics.median(direct_samples)/b
    qs=statistics.median(lookup_samples)/b
    bs=build_s/M
    pred=bs/(ds-qs) if ds>qs else None
    approx=bs/(bs-qs) if bs>qs else None
    del bank
    gc.collect()
    stages={'prediction_build_s':build_s,'direct_samples_s_batch':direct_samples,'lookup_samples_s_batch':lookup_samples}
    dump(out/f'calibration-{b:05}.json',stages)
    print(f'B={b}: calibration finished, build {build_s:.4f} s; predicted {pred}',flush=True)
    # Build a fresh bank; recurrent measurements are independent of left-panel timings.
    bank,setup_s=build(render,b,device)
    records,lower,upper=cumulative(render,bank,stars,setup_s,pred,out/f'progress-{b:05}.json')
    result=dict(batch=b,templates=M,build_us_star=bs*1e6,lookup_us_star=qs*1e6,direct_us_star=ds*1e6,
                prediction_ratio=pred,approx_b_eq_d_ratio=approx,observed_lower_ratio=lower/M if lower is not None else None,
                observed_upper_ratio=upper/M if upper is not None else None,
                cross_resolution_ratio=(upper-lower)/M if upper is not None else None,
                lower_stars=lower,upper_stars=upper,resolution_stars=upper-lower if upper is not None else None,
                measured_status='crossed' if upper is not None else 'no_cross_in_tested_range',
                max_tested_stars=records[-1]['stars'],observed_build_s=setup_s,observed_checkpoints=records,
                warmup_build_batch=16384, allocator='one full warm-build bank released before both timed builds',
                torch=torch.__version__,device_name=torch.cuda.get_device_name(),start_free_bytes=free,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                **stages)
    dump(out/f'batch-{b:05}.json',result)
    del bank
    gc.collect()
    torch.cuda.empty_cache()
    print(f'B={b}: {result["measured_status"]}, bracket {(lower,upper)}',flush=True)


def aggregate(out):
    loaded=sorted((json.loads(p.read_text()) for p in out.glob('batch-*.json')),key=lambda row:row['batch'])
    with (out/'curve.csv.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(loaded)
    os.replace(out/'curve.csv.tmp',out/'curve.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--batch',type=int,nargs='+',default=ORDER)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for b in args.batch:
        if b not in ORDER:
            raise ValueError(b)
        if not (args.out/f'batch-{b:05}.json').exists():
            run_batch(b,args.out)
        aggregate(args.out)
