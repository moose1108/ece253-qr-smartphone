"""Follow-up: per-artifact parameters over-sharpen when chained. Re-tune the three strengths
on the JOINT dev images (one shared setting for both orders), then evaluate on joint test."""
import sys, os, json, csv, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
from qr253.methods import laplacian_sharpen, wiener, clahe, pipeline, identity
from qr253.data import motion_kernel
from qr253.evaluate import run_one

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, '..', 'data', 'synthetic'); RES = os.path.join(HERE, '..', 'results')
GRID = dict(c=[0.0, 0.25, 0.5, 1.0, 2.0], K=[0.03, 0.1, 0.3], clip=[2.0, 4.0, 10.0])


def rows(split):
    out = []
    for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv'))):
        if r['artifact'] == 'joint' and r['split'] == split:
            p = json.loads(r['params'])
            out.append((r['scene'], r['variant'], r['message'], os.path.join(DATA, r['file']),
                        os.path.join(DATA, 'clean', r['scene'] + '.png'), p['length'], p['angle']))
    return out


def evaluate(args):
    prm, order, data = args
    res = []
    for scene, var, msg, f, cf, L, a in data:
        S = (laplacian_sharpen, dict(c=prm['c'], pre_sigma=1.0)) if prm['c'] > 0 else (identity, {})
        M = (wiener, dict(psf=motion_kernel(L, a), K=prm['K']))
        Lw = (clahe, dict(clip=prm['clip'], tiles=4))
        fn = pipeline(order, S, M, Lw)
        row, _ = run_one(lambda i: fn(i), {}, cv2.imread(f), msg, cv2.imread(cf))
        res.append(dict(scene=scene, variant=var, order=order, **prm, correct=row['correct'],
                        detected=row['detected'], ssim=row['ssim']))
    return res


if __name__ == '__main__':
    dev, test = rows('dev'), rows('test')
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with Pool(2) as pool:
        out = pool.map(evaluate, [(c, o, dev) for c in combos for o in ['P1', 'P2']])
    d = pd.DataFrame([x for r in out for x in r])
    g = d.groupby(['c', 'K', 'clip']).agg(correct=('correct', 'sum'), ssim=('ssim', 'mean'))
    g = g.sort_values(['correct', 'ssim'], ascending=False)       # tie-break by SSIM, as in main tuning
    print('dev (both orders, /48):\n', g.head(8).to_string())
    best = dict(zip(['c', 'K', 'clip'], g.index[0]))
    best = {k: float(v) for k, v in best.items()}
    print('chosen on dev:', best)
    with Pool(2) as pool:
        t = pd.DataFrame([x for r in pool.map(evaluate, [(best, o, test) for o in ['P1', 'P2']]) for x in r])
    t.to_csv(os.path.join(RES, 'joint_retuned_test.csv'), index=False)
    d.to_csv(os.path.join(RES, 'joint_retune_dev_grid.csv'), index=False)
    json.dump(best, open(os.path.join(RES, 'joint_retuned_params.json'), 'w'))
    print(t.groupby('order')[['correct', 'detected']].sum(), len(test))
