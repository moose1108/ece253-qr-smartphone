"""Follow-up to joint_retune.py for OUR three modifications.

joint_retune.py re-tunes the baseline chain (Laplacian -> Wiener -> CLAHE) on the joint dev images.
This script does the same for the modified chain (Local USM -> Smoothed RL -> CLAHE blend), with a
grid of the same size (5 x 3 x 3 = 45 settings, one shared setting for both orders):

  S  Local USM strength   alpha_max in {0 (off), 0.5, 1, 2, 4}, alpha_min = alpha_max / 6
                          (the 1:6 ratio of the per-artifact setting 2:12), sigma = 4 as tuned per artifact
  M  Smoothed RL strength n_iter in {10, 30, 80}, smooth_sigma = 0.3 as tuned per artifact
  L  CLAHE blend          clip in {2, 4, 10}, tiles = 4, t_lo = 0.10, t_hi = 0.35 as tuned per artifact

Selection rule is identical to joint_retune.py: most correct decodes over both orders on the joint dev
split, ties broken by mean SSIM. The baseline outputs are not touched.

Outputs
  results/joint_retuned_modified_params.json
  results/joint_retune_modified_dev_grid.csv
  results/joint_retuned_modified_test.csv
"""
import sys, os, json, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import cv2, pandas as pd
from multiprocessing import Pool
from qr253.methods import local_usm, smoothed_rl, clahe_blend, pipeline, identity
from qr253.data import motion_kernel
from qr253.evaluate import run_one
from joint_retune import rows

HERE = os.path.dirname(__file__)
RES = os.path.join(HERE, '..', 'results')
GRID = dict(alpha_max=[0.0, 0.5, 1.0, 2.0, 4.0], n_iter=[10, 30, 80], clip=[2.0, 4.0, 10.0])
FIXED = dict(sigma=4.0, smooth_sigma=0.3, tiles=4, t_lo=0.10, t_hi=0.35)


def chain(prm, psf, order):
    a = prm['alpha_max']
    S = (local_usm, dict(sigma=FIXED['sigma'], alpha_min=a / 6, alpha_max=a)) if a > 0 else (identity, {})
    M = (smoothed_rl, dict(psf=psf, n_iter=prm['n_iter'], smooth_sigma=FIXED['smooth_sigma']))
    L = (clahe_blend, dict(clip=prm['clip'], tiles=FIXED['tiles'], t_lo=FIXED['t_lo'], t_hi=FIXED['t_hi']))
    return pipeline(order, S, M, L)


def evaluate(args):
    prm, order, data = args
    res = []
    for scene, var, msg, f, cf, L, a in data:
        fn = chain(prm, motion_kernel(L, a), order)
        row, _ = run_one(lambda i: fn(i), {}, cv2.imread(f), msg, cv2.imread(cf))
        res.append(dict(scene=scene, variant=var, order=order, **prm, correct=row['correct'],
                        detected=row['detected'], ssim=row['ssim'], time_ms=row['time_ms']))
    return res


if __name__ == '__main__':
    dev, test = rows('dev'), rows('test')
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with Pool(4) as pool:
        out = pool.map(evaluate, [(c, o, dev) for c in combos for o in ['P1', 'P2']])
    d = pd.DataFrame([x for r in out for x in r])
    g = d.groupby(list(GRID)).agg(correct=('correct', 'sum'), ssim=('ssim', 'mean'))
    g = g.sort_values(['correct', 'ssim'], ascending=False)
    print(f'dev (both orders, /{2 * len(dev)}):\n', g.head(8).to_string())
    best = {k: type(GRID[k][0])(v) for k, v in zip(GRID, g.index[0])}     # keep n_iter an int
    best_full = dict(best, alpha_min=best['alpha_max'] / 6, **FIXED)
    print('chosen on dev:', best_full)
    with Pool(2) as pool:
        t = pd.DataFrame([x for r in pool.map(evaluate, [(best, o, test) for o in ['P1', 'P2']]) for x in r])
    t.to_csv(os.path.join(RES, 'joint_retuned_modified_test.csv'), index=False)
    d.to_csv(os.path.join(RES, 'joint_retune_modified_dev_grid.csv'), index=False)
    json.dump(best_full, open(os.path.join(RES, 'joint_retuned_modified_params.json'), 'w'), indent=1)
    print(t.groupby('order')[['correct', 'detected']].sum(), len(test))
