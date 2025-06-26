import sys
import os
sys.path.append(os.path.abspath('../..'))
from detection.config import DATAOPTIONS
from simulation._utils import Stamp
from simulation.object import Star, StarList, StarBatch
from simulation.optics import TelescopeOptics
import torch
import numpy as np

def benchmark_list(device='cuda', repetitions=300):
    torch.set_default_device(device)
    tO = TelescopeOptics(device=device)
    tO.initial_psf(psfinfo = DATAOPTIONS['psf'])
    
    starnum = 1000

    # Warm-up
    test_stamp = Stamp(torch.empty((16,16)))
    for _ in range(100):
        starp = torch.rand(3*starnum) * torch.tensor([16,16,8]*starnum) + torch.tensor([0,0,18]*starnum)
        test_obj = StarList(starp.reshape(starnum,3))
        _ = tO.pixel_integrator_trible(test_obj, test_stamp, withmag=True)
    
    # 正式测试
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = []
    
    test_stamp = Stamp(torch.empty((16,16)))
    for _ in range(repetitions):
        starter.record()
        starp = torch.rand(3*starnum) * torch.tensor([16,16,8]*starnum) + torch.tensor([0,0,18]*starnum)
        test_obj = StarList(starp.reshape(starnum,3))
        _ = tO.pixel_integrator_trible(test_obj, test_stamp, withmag=True)
        ender.record()
        torch.cuda.synchronize()
        timings.append(starter.elapsed_time(ender))

    return timings


def benchmark_batch(device='cuda', repetitions=300, starnum=100, batchsize=1):
    torch.set_default_device(device)
    torch.set_default_dtype(torch.float32)
    tO = TelescopeOptics(device=device)
    tO.initial_psf(psfinfo = DATAOPTIONS['psf'])

    # Warm-up
    test_stamp = Stamp((16,16))
    for _ in range(100):
        starp = torch.rand(3*starnum*batchsize) * torch.tensor([16,16,8]*starnum*batchsize) + torch.tensor([0,0,18]*starnum*batchsize)
        test_obj = StarBatch(starp.reshape(batchsize, starnum, 3))
        _ = tO.pixel_integrator_trible(test_obj, test_stamp, withmag=True, obj_load_stamp=True)
        test_obj.cal_images()
    
    # 正式测试
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = []
    
    test_stamp = Stamp((16,16))
    for _ in range(repetitions):
        starter.record()
        starp = torch.rand(3*starnum*batchsize) * torch.tensor([16,16,8]*starnum*batchsize) + torch.tensor([0,0,18]*starnum*batchsize)
        test_obj = StarBatch(starp.reshape(batchsize, starnum, 3))
        _ = tO.pixel_integrator_trible(test_obj, test_stamp, withmag=True, obj_load_stamp=True)
        test_obj.cal_images()
        ender.record()
        torch.cuda.synchronize()
        timings.append(starter.elapsed_time(ender))

    return timings

def benchmark(function=benchmark_batch, **kargs):
    return function(**kargs)

if __name__ == '__main__':
    print("cuda stats: ", "On" if torch.cuda.is_available() else "Off")
    print("Running benchmark...")
    timings_cpu = benchmark(device='cpu', repetitions=300, starnum=2, batchsize=1)
    timings_cuda = benchmark(device='cuda', repetitions=300, starnum=2, batchsize=1)
    print("CPU timings: ", np.mean(timings_cpu))
    print("CUDA timings: ", np.mean(timings_cuda))

    # result in 143 server:
    # batchsize=1
    # single star: CPU timings:  4.10 ms,   CUDA timings:  5.68 ms
    # double star: CPU timings:  6.01 ms,   CUDA timings:  5.80 ms
    # trible star: CPU timings:  6.03 ms,   CUDA timings:  5.75 ms
    # 100 stars:   CPU timings:  32.18 ms,  CUDA timings:  5.90 ms
    # 1000 stars:  CPU timings:  352.32 ms, CUDA timings:  11.01 ms

    # result in 4070TS:
    # 100 star 1   batchsize:   CPU timings: 29.25 ms,   CUDA timings: 4.83 ms
    # 500 star 1   batchsize:   CPU timings: 149.7 ms,   CUDA timings: 7.60 ms
    # 100 star 10  batchsize:   CPU timings: 362.4 ms,   CUDA timings: 19.2 ms
    # 100 star 100 batchsize:   CPU timings: 4866. ms,   CUDA timings: 213. ms
    # 2   star 1   batchsize:   CPU timings: 6.402 ms,   CUDA timings: 5.09 ms
    # 2   star 10  batchsize:   CPU timings: 15.30 ms,   CUDA timings: 4.94 ms
    # 2   star 100 batchsize:   CPU timings: 54.22 ms,   CUDA timings: 5.04 ms
