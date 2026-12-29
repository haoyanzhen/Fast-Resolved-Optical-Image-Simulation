"""An independent full B=8 repeat, with second-by-second telemetry aligned to stages."""
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def sample_core(path,pid):
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    with path.open('w',newline='',buffering=1) as f:
        writer=csv.writer(f)
        writer.writerow(['epoch_s','monotonic_s','cpu36_user','cpu36_nice','cpu36_system','cpu36_idle',
                         'cpu36_iowait','cpu36_irq','cpu36_softirq','cpu36_steal',
                         'worker_cpu_ns','worker_runqueue_wait_ns','worker_sched_count','voluntary','involuntary'])
        while Path(f'/proc/{pid}/task/{pid}').exists():
            fields=next(line.split() for line in Path('/proc/stat').read_text().splitlines() if line.startswith('cpu36 '))
            td=Path(f'/proc/{pid}/task/{pid}')
            switches={line.split(':')[0]:int(line.split(':')[1]) for line in (td/'status').read_text().splitlines() if line.startswith(('voluntary_ctxt_switches:','nonvoluntary_ctxt_switches:'))}
            writer.writerow([time.time(),time.monotonic(),*fields[1:9],*(td/'schedstat').read_text().split(),
                             switches['voluntary_ctxt_switches'],switches['nonvoluntary_ctxt_switches']])
            time.sleep(1)


def run(out):
    import batch_curve as driver
    out.mkdir(parents=True,exist_ok=False)
    log=(out/'stages.jsonl').open('w',buffering=1)
    def mark(name, extra=None):
        print(json.dumps({'epoch_s':time.time(),'monotonic_s':time.monotonic(),'stage':name,'extra':extra}),file=log)
    def instrument(name):
        original=getattr(driver,name)
        def timed(*args,**kwargs):
            mark(name+'_start', args[1] if name=='build' else None)
            value=original(*args,**kwargs)
            mark(name+'_end',args[1] if name=='build' else None)
            return value
        setattr(driver,name,timed)
    for name in ('build','paired_rates','cumulative'):instrument(name)
    gpu=(out/'gpu.csv').open('w')
    gpu_mon=subprocess.Popen(['taskset','-c','37','nvidia-smi','-i','1',
                '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.free,memory.used,clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu',
                '--format=csv','-l','1'],stdout=gpu,stderr=subprocess.DEVNULL)
    cpu_mon=subprocess.Popen(['taskset','-c','37',sys.executable,__file__,'--cpu',str(out/'cpu36-worker.csv'),str(os.getpid())])
    try:
        mark('formal_start')
        driver.run_batch(8,out)
        driver.aggregate(out)
        mark('formal_end')
    finally:
        for proc in (cpu_mon,gpu_mon):
            proc.terminate()
            proc.wait(timeout=5)
        gpu.close()
        log.close()


if __name__=='__main__':
    if sys.argv[1]=='--cpu':
        sample_core(Path(sys.argv[2]),int(sys.argv[3]))
    else:
        run(Path(sys.argv[1]))
