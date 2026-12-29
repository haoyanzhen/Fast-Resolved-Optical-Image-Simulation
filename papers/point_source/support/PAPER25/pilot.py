import json
import sys
import time
from pathlib import Path
import torch
from archiver import prepare, query


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    device=torch.device('cuda')
    d=prepare('erf','project_triple_gaussian',(16,16),device,torch.float32)
    rows=[]
    for b in (1,4,16,256,1024,16384):
        phase=torch.rand((b,3),device=device)+8
        phase[:,2]=1
        pix=d(phase)
        bank=torch.empty_like(pix)
        loops=128 if b<16384 else 30
        def measure(f):
            for _ in range(12):
                f()
            torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(loops):
                f()
            torch.cuda.synchronize()
            return (time.perf_counter()-start)*1000/loops
        build_ms=measure(lambda:bank.copy_(d(phase)))
        direct_ms=measure(lambda:d(phase))
        rows.append(dict(batch=b,build_batch_ms=build_ms,direct_batch_ms=direct_ms,
                         estimated_full_build_s=2048**2/b*build_ms/1000))
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2)+'\n')
    print(rows,flush=True)
main()
