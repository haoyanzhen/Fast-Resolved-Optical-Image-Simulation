"""Read-only identity check of original PAPER01 and PAPER11/PAPER19 star generators."""
import ast,csv,hashlib,itertools,json,types
import numpy as np
from pathlib import Path
from collections import Counter
E=Path.cwd()/'experiments'
files={}
def file(path):
    p=next(E.glob(path))
    files[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def use(path,fn,env):
    tree=ast.parse(file(path).read_text())
    func=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==fn)
    exec(compile(ast.Module([func],type_ignores=[]),path,'exec'),env)
    return env[fn]
f=types.SimpleNamespace(shape=(16,16),origin=(0,0))
full,tab=use('PAPER08*/reference/paper_benchmark/accuracy.py','make_cases',dict(np=np,product=itertools.product,FLUXES=(1.,1e3,1e6),SEED=20261118))(f,8,16)
src=next((Path.home()/'Documents/crowdedfield').glob('*中文模版/补充实验_20261118/accuracy/three_gaussian_project.json'))
files[str(src)]=hashlib.sha256(src.read_bytes()).hexdigest()
hist=json.loads(src.read_text())['cases']
assert len(tab)==len(hist)==232 and all(all(c[k]==row[k] for k in row) for c,row in zip(hist,tab))
cfg=json.loads(file('PAPER11*/configs/paper11_accuracy.json').read_text())
parts=use('PAPER11*/methods/retest_pixel_accuracy.py','cases',dict(np=np))(f,cfg)
check=use('PAPER19*/methods/benchmark.py','holdout',dict(np=np,acc=types.SimpleNamespace(FLUXES=(1.,1e3,1e6))))(f)
assert np.array_equal(check,np.vstack([parts['screen'],parts['holdout']]))
a=[row for row in csv.DictReader(file('PAPER19*/runs/*_a100/results/accuracy_cuda.csv').open()) if row['fixture']=='three_gaussian_project' and row['method']=='fft_xy']
for name,count in [('full',232),('screen_holdout',39)]:
    assert [int(r['case']) for r in a if r['suite']==name]==list(range(count))
fit=next(x for x in ast.parse(file('PAPER08*/reference/paper_benchmark/methods.py').read_text()).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='PROJECT_FIT')
assert np.array_equal(np.asarray(ast.literal_eval(fit.value)),np.load(E.parent/'data/gaussian_fitting/psf_gaussian_fit.npy').reshape(3,5))
parts['full']=full
out=dict(dependencies=files,identical_232=True,identical_39=True,fit_equal=True,sets={k:dict(digest=hashlib.sha256(x.astype('<f8').tobytes()).hexdigest(),count=len(x),flux=dict(Counter(int(v) for v in x[:,2]))) for k,x in parts.items()})
print(json.dumps(out,indent=2))
