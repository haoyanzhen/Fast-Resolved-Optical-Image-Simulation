import ctypes,os,sys,hashlib,json
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from common import stars,accuracy
config=json.loads(Path('config/plan.json').read_text())
engine,mode=sys.argv[1:3]
jax_mode=engine=='jax'
profile=mode=='profile'
if profile:
    lib=ctypes.CDLL('./libpaper10nvtx.so')
    lib.paper_range_push.argtypes=[ctypes.c_char_p]
    lib.paper_range_pop.argtypes=[]
if jax_mode:
    from jax_render import make,compile_op,p,gpu,jax
    versions=p.meta
    methods=['jax']
    def alloc():return {k:int(x) for k,x in gpu.memory_stats().items()}
else:
    import torch,spectral
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(config['max_gib']*1024**3/torch.cuda.mem_get_info()[1])
    versions=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name())
    methods=['fft_xy','fft_2d']
    def alloc():
        return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                    peak=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
def run(method,b):
    host=stars(16,16,b,np.float32,config['stars_seed'])
    ids=sorted({0,b//2,b-1})
    row=dict(mode=mode,method=method,batch=b,pid=os.getpid(),versions=versions,python=sys.version,device=os.environ['CUDA_VISIBLE_DEVICES'],cpu=sorted(os.sched_getaffinity(0)),indices=ids,sha=hashlib.sha256(host.tobytes()).hexdigest(),before=alloc())
    if jax_mode:
        exe,st=compile_op(make(2,54),b)
        assert st['fft']==['54,54'] and st['compiled_bytes']<config['max_gib']*1024**3
        row.update(st)
        row['prepared']=alloc()
        h,alt=host,host[::-1].copy()
        if profile:resident=jax.device_put(h,gpu).block_until_ready()
        def wall(src):return np.asarray(exe(jax.device_put(src,gpu)))
        def device():return exe(resident).block_until_ready()
    else:
        op=spectral.prepare(method,'project_triple_gaussian',(16,16),'cuda',torch.float32,subdivisions=3,period=26)
        assert op.grid==(26,26,3)
        row['fft']=op.grid
        h=torch.from_numpy(host)
        alt=h.flip(0)
        out=torch.zeros((b,16,16),dtype=torch.float32)
        if profile:resident=h.to('cuda')
        def wall(src):return out.copy_(op(src.to('cuda')))
        def device():
            result=op(resident)
            torch.cuda.synchronize()
            return result
    def check(value):
        arr=np.asarray(value)
        assert arr.shape==(b,16,16) and arr.dtype==np.float32
        err=accuracy(arr[ids],host[ids],16,16)
        assert max(err)<=config['epsilon']
        return err
    if profile or not jax_mode:row['first_check']=check(wall(h))
    if not profile and not jax_mode:torch.cuda.reset_peak_memory_stats()
    for i in range(2):
        wall((alt,h)[i] if jax_mode and not profile else (h,alt)[i])
        if profile:device()
    row['postwarm']=alloc()
    reps=7 if profile or not jax_mode else 3
    row['reps']=reps
    for i in range(reps):
        value=wall((h,alt)[i%2])
        if i==reps-1:row['last_check']=check(value)
        del value
    if profile:
        for i in range(7):
            lib.paper_range_push(f'paper28:{method}:{b}:{i}'.encode())
            try:result=device()
            finally:lib.paper_range_pop()
            if i==6:row['resident_check']=check(result if jax_mode else result.cpu())
            del result
    else:
        row['after']=alloc()
        row['peak_bytes']=row['after']['peak_bytes_in_use' if jax_mode else 'peak']
        assert row['peak_bytes']>0
    row['utc']=datetime.now(timezone.utc).isoformat()
    with Path('results/measurements.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(method,b,mode,row.get('peak_bytes'),row['last_check'],flush=True)
for m in methods:
    for b in ([int(sys.argv[3])] if jax_mode and not profile else config['batches']):
        run(m,b)
        if jax_mode:jax.clear_caches()
