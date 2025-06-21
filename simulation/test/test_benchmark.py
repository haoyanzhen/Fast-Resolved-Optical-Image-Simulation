import sys
import os
sys.path.append(os.path.abspath('../..'))
from detection.config import DATAOPTIONS
from simulation._utils import Stamp
from simulation.object import Star, StarList
from simulation.optics import TelescopeOptics
import torch
import numpy as np

def benchmark(device='cuda', repetitions=300):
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

if __name__ == '__main__':
    print("cuda stats: ", "On" if torch.cuda.is_available() else "Off")
    print("Running benchmark...")
    timings_cpu = benchmark("cpu",1000)
    timings_cuda = benchmark("cuda",1000)
    print("CPU timings: ", np.mean(timings_cpu))
    print("CUDA timings: ", np.mean(timings_cuda))

    # result in 143 server:
    # single star: CPU timings:  4.10 ms,   CUDA timings:  5.68 ms
    # double star: CPU timings:  6.01 ms,   CUDA timings:  5.80 ms
    # trible star: CPU timings:  6.03 ms,   CUDA timings:  5.75 ms
    # 100 stars:   CPU timings:  32.18 ms,  CUDA timings:  5.90 ms
    # 1000 stars:  CPU timings:  352.32 ms, CUDA timings:  11.01 ms
