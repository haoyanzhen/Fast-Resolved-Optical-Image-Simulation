"""PAPER20 supplemental A100 matched-error comparisons for two PSF classes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import kernels
import spectral
from paper_benchmark import accuracy, methods
from sweep import HASH, GIB, star_list


def measure(psf, method, batch, chunk, settings):
    side, shape = 16, (16,16)
    device, dtype = torch.device("cuda:0"), torch.float32
    points = torch.from_numpy(star_list(side)[:batch])
    indices = np.unique(np.linspace(0,batch-1,17,dtype=int))
    fixture = accuracy.Fixture(psf, psf, shape=shape)
    expected = accuracy.reference(points[indices].numpy().astype(np.float64), fixture, 32)
    if method == "fft_2d":
        instance = spectral.prepare(method, psf, shape, device, dtype, settings)
    elif method == "midpoint_2d":
        instance = kernels.prepare(method, psf, shape, device, dtype, settings)
    else:
        instance = methods.prepare(method, psf, shape, device, dtype, oversample=settings, order=2)
    output = torch.zeros((batch, *shape), dtype=dtype)
    def render():
        for start in range(0,batch,chunk):
            output[start:start+chunk].copy_(instance(points[start:start+chunk].to(device)))
    render()
    errors = accuracy.error_metrics(output[indices].numpy(), expected)
    peak, flux = float(errors[:,1].max()), float(errors[:,3].max())
    row = dict(psf=psf, method=method, batch=batch, chunk=chunk, setting=settings,
               order=2 if method=="taylor" else None, grid=getattr(instance,"grid",None),
               peak_error=peak, flux_error=flux)
    if max(peak,flux)>1e-5:
        return dict(row,status="accuracy")
    render()
    wall = []
    for _ in range(7):
        start=perf_counter()
        render()
        wall.append((perf_counter()-start)*1e6/batch)
    row.update(wall_us=wall,median_wall_us=float(np.median(wall)),status="ok")
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    assert sha256(Path("psf_gaussian_fit.npy").read_bytes()).hexdigest() == HASH
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    free,total=torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(min(24*GIB,int(.70*free))/total)
    plan=[("moffat",m,b,128 if m=="midpoint_2d" else b,n)
          for b in (512,2048) for m,n in (("fft_2d",5),("taylor",10),("midpoint_2d",160))]
    plan.extend(("numeric",m,32,4,256) for m in ("fft_2d","midpoint_2d"))
    output=[]
    with torch.inference_mode():
        for row in plan:
            output.append(measure(*row))
            torch.cuda.empty_cache()
            args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
            print(output[-1],flush=True)


if __name__ == "__main__":
    main()
