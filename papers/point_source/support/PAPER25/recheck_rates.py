"""Post-sweep timing repeat: complete bank, identical catalogues; no change to primary data."""
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
import torch

from archiver import prepare,query,SHAPE
from batch_curve import catalogue, build, elapsed_calls, dump, ORDER, N


def counters():
    r=resource.getrusage(resource.RUSAGE_THREAD)
    sched=Path('/proc/thread-self/schedstat').read_text().strip().split()
    return {'wall_ns':time.monotonic_ns(),'thread_cpu_ns':time.thread_time_ns(),
            'voluntary':r.ru_nvcsw,'involuntary':r.ru_nivcsw,
            'scheduler_cpu_ns':int(sched[0]),'scheduler_runqueue_wait_ns':int(sched[1])}


@torch.inference_mode()
def main(out):
    if len(list(out.glob('batch-*.json')))!=15:
        raise ValueError('Formal experiment not finished')
    if (out/'rate-recheck.json').exists():
        return
    torch.set_num_threads(1)
    device=torch.device('cuda')
    free,total=torch.cuda.mem_get_info()
    if free<6*1024**3:
        raise RuntimeError(f'Insufficient GPU memory: {free}')
    torch.cuda.set_per_process_memory_fraction(5.6*1024**3/total)
    render=prepare('erf','project_triple_gaussian',SHAPE,device,torch.float32)
    samples=catalogue(device)
    monitor_file=(out/'rate-recheck-gpu.csv').open('w')
    # A separate core avoids perturbing the timed thread pinned to core 36.
    monitor=subprocess.Popen(['taskset','-c','37','nvidia-smi','-i','1',
             '--query-gpu=timestamp,utilization.gpu,utilization.memory,clocks.sm,pstate,power.draw,memory.free',
             '--format=csv','-l','1'],stdout=monitor_file,stderr=subprocess.DEVNULL)
    try:
        bank,ignored_build=build(render,1024,device)
        report={'scope':'Independent post-sweep repeat on the full device bank, created at batch 1024. No primary values replaced.',
                'clock':'wall_ns is CLOCK_MONOTONIC; gpu_csv uses server local clock',
                'start_epoch_s':time.time(),'start_monotonic_ns':time.monotonic_ns(),'bank_build_s':ignored_build,'data':[]}
        for b in ORDER:
            stars=samples[-b:]
            fns={'direct':lambda:render(stars),'lookup':lambda:query(bank,N,stars)}
            for fn in fns.values():elapsed_calls(fn,32)
            cases=[]
            for count,repeats in ((10,11),(256,5)):
                for i in range(repeats):
                    pair=('direct','lookup') if i%2==0 else ('lookup','direct')
                    for method in pair:
                        before=counters()
                        elapsed=elapsed_calls(fns[method],count)
                        after=counters()
                        cases.append({'count':count,'rep':i,'method':method,
                                      'per_call_s':elapsed/count,'start_monotonic_ns':before['wall_ns'],
                                      'end_monotonic_ns':after['wall_ns'],
                                      'thread_cpu_ns':after['thread_cpu_ns']-before['thread_cpu_ns'],
                                      'runqueue_wait_ns':after['scheduler_runqueue_wait_ns']-before['scheduler_runqueue_wait_ns'],
                                      'involuntary_switches':after['involuntary']-before['involuntary'],
                                      'voluntary_switches':after['voluntary']-before['voluntary']})
            report['data'].append({'batch':b,'cases':cases})
        report['end_epoch_s']=time.time()
        dump(out/'rate-recheck.json',report)
    finally:
        monitor.terminate()
        monitor.wait(timeout=10)
        monitor_file.close()

if __name__=='__main__':
    main(Path(sys.argv[1]))
