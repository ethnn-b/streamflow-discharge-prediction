"""Celerity sweep on the full PIMF (arm ARLanc): network-wide and receiver nRMSE / nMAE against c = 100.

c = 100 is read from res_main; the other six celerities from res_celerity_pimf, produced by
  python rerun_expts/drive_ablation.py mahanadi --protocol transductive --arms ARLanc \
      --celerities 25,50,75,150,200,350 --out res_celerity_pimf
Each entry is the mean over the 20 seed x gap cells of the per-cell percentage change against c = 100
(negative = lower error); p is a one-sample t-test on the four per-gap-length means (df = 3), uncorrected.
"""
import json, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); os.chdir(os.path.dirname(HERE))
from rerun_expts.common import load_network

df, st, _, D, C, rec = load_network('mahanadi'); SC = {s: float(df[s].mean()) for s in st}
CEL, GAPS, SEEDS = [25, 50, 75, 100, 150, 200, 350], [3, 7, 30, 100], [42, 1, 2, 3, 4]

def path(c, g, s):
    return (f'rerun_expts/res_main/mahanadi_ARLanc_f0_s{s}_{g}.json' if c == 100 else
            f'rerun_expts/res_celerity_pimf/mahanadi_ARLanc_f0_s{s}_{g}_c{c}.json')

def val(f, keep, m):
    r = json.load(open(f))
    return np.mean([100 * x[m] / SC[s] for s, x in r['per_station'].items() if x and s in keep])

if __name__ == '__main__':
    for scope, keep in (('all 12 gauges', set(st)), ('5 receivers', set(rec))):
        for m in ('RMSE', 'MAE'):
            print(f'{scope}, n{m}: change against c=100 by gap (3, 7, 30, 100 d), mean, cells lower, p')
            for c in CEL:
                by = [[100 * (val(path(c, g, s), keep, m) / val(path(100, g, s), keep, m) - 1) for s in SEEDS] for g in GAPS]
                allp = [x for v in by for x in v]; means = [np.mean(v) for v in by]
                p = stats.ttest_1samp(means, 0)[1] if c != 100 else float('nan')
                print(f'  c={c:3d}', ' '.join(f'{x:+6.2f}' for x in means), f'  mean {np.mean(allp):+.2f}  lower {sum(x < 0 for x in allp)}/20  p={p:.3f}')
