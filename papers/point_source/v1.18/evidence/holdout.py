"""Rebuild the common-target holdout statistics and the selected signed residual."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parent
code = root / 'accuracy-code'
sys.path.insert(0, str(code))
from paper_benchmark import accuracy, methods
import kernels
from retest_pixel_accuracy import cases, make_renderer

torch.set_num_threads(2)
settings = list(csv.DictReader((root / 'accuracy-validated-settings.csv').open()))
figures = root.parent / 'picture'
parser = argparse.ArgumentParser()
parser.add_argument('--figure-only', action='store_true', help='Rebuild the central-star example only')
args = parser.parse_args()
statistics = []
for row in settings:
    selected_method = (row['fixture'], row['method'], row['backend']) == ('three_gaussian_project', 'taylor', 'cpu')
    if args.figure_only and not selected_method:
        continue
    if row['result'] != 'pass' or row['stage'] == 'full':
        continue
    fixture = next(f for f in accuracy.FIXTURES if f.name == row['fixture'])
    config_name = 'paper11_numeric_confirmation' if fixture.psf == 'numeric' else 'paper11_accuracy'
    config = json.loads((code / (config_name + '.json')).read_text())
    inputs = cases(fixture, config)['holdout']
    if row['stage'] == 'screen_holdout':
        with (root / ('paper19-accuracy-' + row['backend'] + '.csv')).open() as handle:
            records = [r for r in csv.DictReader(handle) if r['suite']=='screen_holdout'
                       and r['fixture']==fixture.name and r['method']==row['method'] and int(r['case'])>=15]
        assert [int(r['case']) for r in records] == list(range(15,39))
        metrics = np.array([[float(r[k]) for k in accuracy.METRICS] for r in records])
    else:
        ref = accuracy.reference(inputs, fixture, 24)
        n = int(row['n_per_axis']) if row['n_per_axis'] else None
        order = int(row['taylor_order']) if row['taylor_order'] else None
        model = make_renderer(row['method'],fixture,n,order,config,kernels,methods)
        image = model(inputs)
        metrics = accuracy.error_metrics(image,ref)
    assert len(metrics)==24 and metrics[:,[1,3]].max() <= 1e-5
    for flux in [None,1,1000,1000000]:
        subset = metrics if flux is None else metrics[inputs[:,2]==flux]
        result = dict(psf=fixture.name, method=row['method'], device=row['backend'], flux=flux or 'all', count=len(subset))
        for index in [0,1,3,4]:
            for label, value in zip(('median','p90','max'),np.percentile(subset[:,index],[50,90,100])):
                result[f'{accuracy.METRICS[index]}_{label}'] = value
        statistics.append(result)
    if selected_method:
        center = np.array(fixture.shape[::-1]) / 2
        i = int(np.argmin(np.linalg.norm(inputs[:, :2] - center, axis=1)))
        residual = (image[i].astype(float)-ref[i])/ref[i].max()
        fig, axes = plt.subplots(1,2,figsize=(7.2,3.2),layout='constrained')
        for ax,data,title,cmap,lo,hi in zip(axes,[ref[i]/ref[i].max(),residual*1e7],['Reference / reference peak','Signed residual / reference peak'],['gray','RdBu_r'],[0,-np.abs(residual).max()*1e7],[1,np.abs(residual).max()*1e7]):
            obj=ax.imshow(data,origin='lower',cmap=cmap,vmin=lo,vmax=hi,extent=[0,16,0,16],interpolation='nearest')
            ax.set(title=title,xlabel='x (pixel)',ylabel='y (pixel)',xticks=[0,4,8,12,16],yticks=[0,4,8,12,16])
            fig.colorbar(obj,ax=ax,shrink=.79,label='Normalized intensity' if lo==0 else 'Residual ($10^{-7}$)')
        fig.savefig(figures/'revision-residual.pdf')
        print('residual',i,inputs[i],np.percentile(metrics[:,1],[50,90,100]),flush=True)
        (root/'residual-case.json').write_text(json.dumps(dict(case=i,selection='nearest holdout star to geometric image center',star=inputs[i].tolist(),peak_quantiles=np.percentile(metrics[:,1],[50,90,100]).tolist()),indent=2))
if args.figure_only:
    raise SystemExit(0)
with (root/'holdout-statistics.csv').open('w') as handle:
    writer=csv.DictWriter(handle,statistics[0].keys())
    writer.writeheader()
    writer.writerows(statistics)
