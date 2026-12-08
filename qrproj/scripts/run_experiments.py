"""Tune every method on the dev scenes, freeze the parameters, evaluate on the test scenes.

Outputs
  results/params.json          chosen parameters (dev only)
  results/dev_grid.csv         every dev grid point
  results/test_runs.csv        one row per (image, method) on the test split
"""
import sys, os, json, csv, itertools, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, cv2
from qr253.data import motion_kernel
from qr253.methods import REGISTRY, usm, wiener, clahe, local_usm, smoothed_rl, clahe_blend, \
    laplacian_sharpen, richardson_lucy, gamma_correct, pipeline
from qr253.evaluate import run_one

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, '..', 'data', 'synthetic')
RES = os.path.join(HERE, '..', 'results')
os.makedirs(RES, exist_ok=True)

GRIDS = {
    'USM': dict(sigma=[1.0, 2.0, 3.0, 4.0, 5.0], alpha=[0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]),
    'Laplacian': dict(c=[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0], pre_sigma=[0.0, 0.7, 1.0, 1.5]),
    'Local USM (ours)': dict(sigma=[2.0, 3.0, 4.0, 5.0], alpha_min=[0.5, 1.0, 2.0], alpha_max=[4.0, 6.0, 8.0, 12.0]),
    'Wiener': dict(K=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]),
    'RL': dict(n_iter=[5, 10, 20, 30, 50, 80]),
    'Smoothed RL (ours)': dict(n_iter=[10, 20, 30, 50, 80], smooth_sigma=[0.3, 0.5, 0.7]),
    'Gamma': dict(gamma=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5]),
    'CLAHE': dict(clip=[2.0, 3.0, 4.0, 6.0, 10.0], tiles=[4, 8, 16]),
    'CLAHE blend (ours)': dict(clip=[2.0, 3.0, 4.0, 6.0, 10.0], tiles=[4, 8, 16], t_lo=[0.10, 0.20], t_hi=[0.35, 0.50]),
    'None': {},
}


def grid(g):
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


def load_rows(artifact, split):
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))
            if r['artifact'] == artifact and r['split'] == split]
    for r in rows:
        r['img'] = cv2.imread(os.path.join(DATA, r['file']))
        r['clean'] = cv2.imread(os.path.join(DATA, 'clean', r['scene'] + '.png'))
        r['p'] = json.loads(r['params'])
    return rows


def psf_for(r, kernel_mode):
    L, a = r['p']['length'], r['p']['angle']
    if kernel_mode == 'mismatch':      # what happens when our kernel estimate is off
        L, a = L * 1.2, a + 10
    return motion_kernel(L, a)


_ROWS = {}


def _score(args):
    artifact, name, params = args
    fn = REGISTRY[artifact][name]
    acc, ssim = 0, 0.0
    for r in _ROWS[artifact]:
        kw = dict(params)
        if artifact == 'motion' and name != 'None':
            kw['psf'] = psf_for(r, 'known')
        row, _ = run_one(fn, kw, r['img'], r['message'], r['clean'])
        acc += row['correct']; ssim += row['ssim']
    return acc, ssim / len(_ROWS[artifact])


def tune(artifact, rows, writer):
    from multiprocessing import Pool
    _ROWS[artifact] = rows
    chosen = {}
    for name, fn in REGISTRY[artifact].items():
        best = None
        plist = list(grid(GRIDS[name]))
        with Pool(2) as pool:
            scores = pool.map(_score, [(artifact, name, p) for p in plist])
        for params, score in zip(plist, scores):
            writer.writerow(dict(artifact=artifact, method=name, params=json.dumps(params),
                                 dev_correct=score[0], dev_n=len(rows), dev_ssim=round(score[1], 4)))
            if best is None or score > best[0]:
                best = (score, params)
        chosen[name] = best[1]
        print(f'  {artifact:9s} {name:20s} dev {best[0][0]}/{len(rows)}  {best[1]}', flush=True)
    return chosen


def evaluate(artifact, rows, params, writer, kernel_mode='known'):
    for r in rows:
        for name, fn in REGISTRY[artifact].items():
            kw = dict(params[artifact][name])
            if artifact == 'motion' and name != 'None':
                kw['psf'] = psf_for(r, kernel_mode)
            row, _ = run_one(fn, kw, r['img'], r['message'], r['clean'])
            writer.writerow(dict(artifact=artifact, kernel=kernel_mode, scene=r['scene'], variant=r['variant'],
                                 method=name, **{k: row[k] for k in ['detected', 'correct', 'outcome',
                                                                      'time_ms', 'psnr', 'ssim']}))


def joint_methods(params):
    P = params
    base = {a: max([m for m in REGISTRY[a] if m not in ('None',) and '(ours)' not in m],
                   key=lambda m: P['_dev_score'][a][m]) for a in ['spatial', 'motion', 'lowlight']}
    fns = {**REGISTRY['spatial'], **REGISTRY['motion'], **REGISTRY['lowlight']}
    sets = {'baseline': base,
            'modified': {'spatial': 'Local USM (ours)', 'motion': 'Smoothed RL (ours)', 'lowlight': 'CLAHE blend (ours)'}}
    return sets, fns


def run_joint(rows, params, writer, kernel_mode='known'):
    sets, fns = joint_methods(params)
    for r in rows:
        k = psf_for(r, kernel_mode)
        row, _ = run_one(REGISTRY['spatial']['None'], {}, r['img'], r['message'], r['clean'])
        writer.writerow(dict(artifact='joint', kernel=kernel_mode, scene=r['scene'], variant=r['variant'],
                             method='None', **{k_: row[k_] for k_ in ['detected', 'correct', 'outcome', 'time_ms', 'psnr', 'ssim']}))
        for set_name, chosen in sets.items():
            S = (fns[chosen['spatial']], params['spatial'][chosen['spatial']])
            M = (fns[chosen['motion']], dict(params['motion'][chosen['motion']], psf=k))
            L = (fns[chosen['lowlight']], params['lowlight'][chosen['lowlight']])
            for order in ['P1', 'P2']:
                fn = pipeline(order, S, M, L)
                row, _ = run_one(lambda img: fn(img), {}, r['img'], r['message'], r['clean'])
                writer.writerow(dict(artifact='joint', kernel=kernel_mode, scene=r['scene'], variant=r['variant'],
                                     method=f'{order} {set_name}', **{k_: row[k_] for k_ in
                                     ['detected', 'correct', 'outcome', 'time_ms', 'psnr', 'ssim']}))
    return sets


def main():
    t0 = time.time()
    params, dev_score = {}, {}
    with open(os.path.join(RES, 'dev_grid.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['artifact', 'method', 'params', 'dev_correct', 'dev_n', 'dev_ssim'])
        w.writeheader()
        for art in ['spatial', 'motion', 'lowlight']:
            rows = load_rows(art, 'dev')
            params[art] = tune(art, rows, w)
    # dev scores of chosen params (used to pick the baseline for the joint pipelines)
    import pandas as pd
    g = pd.read_csv(os.path.join(RES, 'dev_grid.csv'))
    params['_dev_score'] = {a: {m: float(g[(g.artifact == a) & (g.method == m)]
                                         .apply(lambda r: r.dev_correct + r.dev_ssim, axis=1).max())
                                for m in REGISTRY[a]} for a in REGISTRY}
    fields = ['artifact', 'kernel', 'scene', 'variant', 'method', 'detected', 'correct', 'outcome',
              'time_ms', 'psnr', 'ssim']
    with open(os.path.join(RES, 'test_runs.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for art in ['spatial', 'motion', 'lowlight']:
            rows = load_rows(art, 'test')
            evaluate(art, rows, params, w)
            if art == 'motion':
                evaluate(art, rows, params, w, kernel_mode='mismatch')
            print('  test done:', art, flush=True)
        jrows = load_rows('joint', 'test')
        sets = run_joint(jrows, params, w)
        run_joint(jrows, params, w, kernel_mode='mismatch')
        params['_joint_sets'] = sets
    json.dump(params, open(os.path.join(RES, 'params.json'), 'w'), indent=1)
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
