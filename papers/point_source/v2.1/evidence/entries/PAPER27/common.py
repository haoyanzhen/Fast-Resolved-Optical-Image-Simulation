import json,hashlib
from pathlib import Path
import numpy as np
cfg=json.loads(Path('config/accuracy.json').read_text())
fit_file = Path("psf_gaussian_fit.npy")
assert hashlib.sha256(fit_file.read_bytes()).hexdigest() == "781607966b28298f7f5830747283395332fc074d71cee14bea767dc18e6c02c0"
fit = np.load(fit_file).reshape(3, 5)
components = [(a*sx*sy / sum(r[0]*r[3]*r[4] for r in fit), x-128.5, y-128.5, sx, sy)
              for a,x,y,sx,sy in fit]
def stars(h,w,b,dtype,seed=20261118):
    p=np.random.default_rng(seed).random((b,3))
    return np.column_stack((w/2+p[:,0]-.5,h/2+p[:,1]-.5,10**(2+3*p[:,2]))).astype(dtype)

def accuracy(actual,data,h,w):
    x,y,f=data.astype("float64").T
    ref=np.zeros((len(x),h,w))
    for wt,dx,dy,sx,sy in components:
        px=np.diff(ndtr((np.arange(w+1)-x[:,None]-dx)/sx))
        py=np.diff(ndtr((np.arange(h+1)-y[:,None]-dy)/sy))
        ref+=wt*f[:,None,None]*py[:,:,None]*px[:,None,:]
    assert actual.shape==ref.shape and np.isfinite(actual).all()
    d=actual-ref
    return [float(np.max(abs(d).max((1,2))/ref.max((1,2)))),
            float(np.max(abs(d.sum((1,2)))/ref.sum((1,2))))]

from itertools import product
from scipy.special import ndtr
import csv
q=json.loads(Path("config/p11.json").read_text())
iden=json.loads(Path("config/identities.json").read_text())
anchors=[(7,7),(0,7),(15,0)]
flux=q['flux_levels']
rng=np.random.default_rng(q['holdout_seed'])
groups={}
for name in ['screen','holdout']:
    groups[name]=np.array([(x+u,y+v,flux[i%3]) for x,y in anchors for i,(u,v) in enumerate(q['screen_phases_xy'] if name=='screen' else rng.random((8,2)))])
full=[]
for x,y in anchors:
    full.extend((x+u,y+v,flux[i%3]) for i,(u,v) in enumerate(product(np.arange(8)/8,repeat=2)))
    full.extend((x+u,y+v,1e6) for u,v in [(1e-6,.999999),(.999999,1e-6)])
    full.extend((x+u,y+v,f) for u,v in [(0.,0.),(.5,.5)] for f in flux)
full.extend((7+u,7+v,1e3) for u,v in np.random.default_rng(cfg['full_seed']).uniform(size=(16,2)))
groups['full']=np.array(full)
for k,d in groups.items(): assert hashlib.sha256(d.astype('<f8').tobytes()).hexdigest()==iden['sets'][k]['digest']
for key in ('screen26','holdout26','confirm26'):groups[key]=stars(16,16,256,np.float32,cfg[key])
groups['edge26']=np.array([(x+u,y+v,flux[i%3]) for i,(u,v) in enumerate(q['screen_phases_xy']) for x,y in anchors],np.float32)
d=np.concatenate(list(groups.values())).astype('float64')
assert d.shape==(1054,3)
keys=[(name,i) for name,cat in groups.items() for i in range(len(cat))]
def ref(gl=False):
    x,y,f=d.T
    out=np.zeros((len(d),16,16))
    nodes,weights=np.polynomial.legendre.leggauss(24)
    def axis(c,s):
        if not gl:return np.diff(ndtr((np.arange(17)-c[:,None])/s),axis=1)
        w=(np.arange(16)[:,None]+(nodes+1)/2-c[:,None,None])/s
        return (np.exp(-.5*w*w)@(weights/2))/(np.sqrt(2*np.pi)*s)
    for weight,dx,dy,sx,sy in components:
        out+=weight*axis(y+dy,sy)[:,:,None]*axis(x+dx,sx)[:,None,:]
    return out*f[:,None,None]
reference=ref()
def errs(out):
    diff=out-reference
    return np.stack([np.abs(diff).max((1,2))/reference.max((1,2)),np.abs(diff.sum((1,2)))/reference.sum((1,2))],1)
audit=errs(ref(True)).max(0)
assert audit.max()<=1e-12
