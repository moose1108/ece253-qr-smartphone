"""Mixed-severity experiment: ONE parameter set per method must handle clean + mild + moderate + severe.

1. Tune every method on the dev scenes of data/synthetic_mixed (all severities pooled, clean
   included). Score = summed jittered exact-decode rate (qr253/jitter.py, 8 decodes per output);
   ties broken by the score on clean images (do no harm), then by grid order.
2. Freeze the parameters and evaluate the test scenes, reporting
     * overall jittered accuracy with a 95 % bootstrap interval over test scenes
     * accuracy per severity level, incl. 'clean' (= do-no-harm)
     * paired difference ours - each baseline / unprocessed, per image, bootstrap over scenes
Motion is run with the exact PSF and with a small estimation error (length x1.1, angle +4 deg);
each condition is tuned separately.

Outputs (results/mixed/): params.json, dev_grid.csv, test_runs.csv, summary.csv, paired.csv
Usage: python scripts/run_mixed.py [--workers 6] [--artifacts spatial motion lowlight]
"""
import sys, os, csv, json, itertools, argparse, time
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
from qr253.methods import REGISTRY
from qr253.data import motion_kernel
from qr253.jitter import versions

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
# set through the command line; passed to worker processes via the environment
DATA = os.path.join(ROOT, 'data', os.environ.get('QR_EXP_DATA', 'synthetic_mixed'))
OUT = os.path.join(ROOT, 'results', os.environ.get('QR_EXP_OUT', 'mixed'))
WIDE = os.environ.get('QR_WIDE_GRID') == '1'

GRIDS = {   # ranges widened vs. the original run, where the chosen value sat on a grid edge
    'None': {},
    'USM': dict(sigma=[1.0, 2.0, 3.0, 4.0, 5.0], alpha=[0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]),
    'Laplacian': dict(c=[0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0], pre_sigma=[0.0, 0.7, 1.0, 1.5]),
    'Local USM (ours)': dict(sigma=[2.0, 3.0, 4.0, 5.0], alpha_min=[0.0, 0.5, 1.0, 2.0],
                             alpha_max=[4.0, 6.0, 8.0, 12.0, 16.0, 20.0]),
    'Wiener': dict(K=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3]),
    'RL': dict(n_iter=[5, 10, 20, 30, 50, 80, 120]),
    'Smoothed RL (ours)': dict(n_iter=[10, 20, 30, 50, 80, 120], smooth_sigma=[0.2, 0.3, 0.5, 0.7]),
    'Gamma': dict(gamma=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]),
    'CLAHE': dict(clip=[1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 16.0], tiles=[4, 8, 16]),
    'CLAHE blend (ours)': dict(clip=[1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 16.0], tiles=[4, 8, 16],
                               t_lo=[0.05, 0.10, 0.20], t_hi=[0.30, 0.45, 0.60]),
}
def widen():   # stress tests: let the modifications reach their extremes (0 smoothing = plain RL)
    GRIDS['Smoothed RL (ours)'] = dict(n_iter=[10, 20, 30, 50, 80, 120],
                                       smooth_sigma=[0.0, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5])
    GRIDS['Local USM (ours)'] = dict(sigma=[2.0, 3.0, 4.0, 5.0], alpha_min=[0.0, 0.5, 1.0, 2.0],
                                     alpha_max=[4.0, 6.0, 8.0, 12.0, 16.0, 24.0])
    GRIDS['CLAHE blend (ours)'] = dict(clip=[1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 16.0], tiles=[4, 8, 16],
                                       t_lo=[0.02, 0.05, 0.10, 0.20], t_hi=[0.30, 0.45, 0.60, 0.80])
if WIDE:
    widen()
PSF_CONDITIONS = {'exact': (1.0, 0.0), 'small_error': (1.1, 4.0)}

_DET = None
_ROWS = {}


def decode_ok(img, msg):
    global _DET
    if _DET is None:
        _DET = cv2.QRCodeDetector()
    try:
        return (_DET.detectAndDecode(img)[0] or '') == msg
    except cv2.error:
        return False


def score(img, msg):
    ok = [decode_ok(im, msg) for _, im, _ in versions(img)]
    return int(ok[0]), sum(ok) / len(ok)


def load(art, split):
    key = (art, split)
    if key not in _ROWS:
        rows = [r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))
                if r['artifact'] == art and r['split'] == split]
        for r in rows:
            r['img'] = cv2.imread(os.path.join(DATA, r['file']))
            r['p'] = json.loads(r['params'])
        _ROWS[key] = rows
    return _ROWS[key]


def kwargs_for(art, name, params, r, cond):
    kw = dict(params)
    if art == 'motion' and name != 'None':
        ls, da = PSF_CONDITIONS[cond]
        kw['psf'] = motion_kernel(r['p']['length'] * ls, r['p']['angle'] + da)
    return kw


def grid(g):
    keys = list(g)
    for vals in itertools.product(*[g[k] for k in keys]):
        yield dict(zip(keys, vals))


def tune_job(args):
    art, cond, name, params = args
    fn = REGISTRY[art][name]
    tot, clean = 0.0, 0.0
    for r in load(art, 'dev'):
        _, j = score(fn(r['img'], **kwargs_for(art, name, params, r, cond)), r['message'])
        tot += j
        clean += j if r['level'] == 'clean' else 0.0
    return art, cond, name, params, tot, clean


def test_job(args):
    art, cond, idx, chosen = args
    r = load(art, 'test')[idx]
    out = []
    for name, fn in REGISTRY[art].items():
        t0 = time.perf_counter()
        proc = fn(r['img'], **kwargs_for(art, name, chosen[name], r, cond))
        ms = 1000 * (time.perf_counter() - t0)
        single, jit = score(proc, r['message'])
        out.append(dict(artifact=art, psf=cond, scene=r['scene'], variant=r['variant'], level=r['level'],
                        method=name, single=single, jit=round(jit, 4), ms=round(ms, 1)))
    return out


def boot_ci(per_scene_vals, n_boot=2000, seed=0):
    """per_scene_vals: {scene: [values]} -> 95 % CI of the pooled mean, resampling scenes."""
    rng = np.random.default_rng(seed)
    sc = list(per_scene_vals)
    sums = np.array([np.sum(per_scene_vals[s]) for s in sc]); cnt = np.array([len(per_scene_vals[s]) for s in sc])
    idx = rng.integers(0, len(sc), (n_boot, len(sc)))
    m = sums[idx].sum(1) / cnt[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(rows, conds):
    summary, paired = [], []
    for art, cond in conds:
        R = [r for r in rows if r['artifact'] == art and r['psf'] == cond]
        LEVELS = list(dict.fromkeys(r['level'] for r in R))
        names = list(REGISTRY[art])
        for m in names:
            g = [r for r in R if r['method'] == m]
            ps = {}
            for r in g:
                ps.setdefault(r['scene'], []).append(r['jit'])
            lo, hi = boot_ci(ps)
            row = dict(artifact=art, psf=cond, method=m, n=len(g),
                       single_pct=round(100 * np.mean([r['single'] for r in g]), 1),
                       jit_pct=round(100 * np.mean([r['jit'] for r in g]), 1),
                       ci_low=round(100 * lo, 1), ci_high=round(100 * hi, 1))
            for lv in LEVELS:
                gl = [r['jit'] for r in g if r['level'] == lv]
                row[f'{lv}_pct'] = round(100 * np.mean(gl), 1) if gl else ''
            row['median_ms'] = float(np.median([r['ms'] for r in g]))
            summary.append(row)
        ours = [m for m in names if '(ours)' in m][0]
        by = {(r['scene'], r['variant'], r['method']): r['jit'] for r in R}
        keys = sorted({(r['scene'], r['variant']) for r in R})
        for other in [m for m in names if m != ours]:
            for subset in ['all'] + LEVELS:
                ks = [k for k in keys if subset == 'all' or
                      next(r['level'] for r in R if (r['scene'], r['variant']) == k) == subset]
                if not ks:
                    continue
                ps = {}
                for s, v in ks:
                    ps.setdefault(s, []).append(by[(s, v, ours)] - by[(s, v, other)])
                d = np.mean([x for v in ps.values() for x in v])
                lo, hi = boot_ci(ps)
                paired.append(dict(artifact=art, psf=cond, comparison=f'{ours} - {other}', subset=subset,
                                   n=len(ks), diff_pct=round(100 * d, 1),
                                   ci_low=round(100 * lo, 1), ci_high=round(100 * hi, 1),
                                   significant=int(lo > 0 or hi < 0)))
    return summary, paired


def write(name, data):
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        fields = list(dict.fromkeys(k for row in data for k in row))     # levels differ per artifact
        w = csv.DictWriter(f, fieldnames=fields, restval=''); w.writeheader(); w.writerows(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--artifacts', nargs='+', default=['spatial', 'motion', 'lowlight'])
    ap.add_argument('--data', default='synthetic_mixed', help='folder under data/ with manifest.csv')
    ap.add_argument('--out', default='mixed', help='folder under results/')
    ap.add_argument('--wide-grid', action='store_true', help='wider grids for the three modifications')
    ap.add_argument('--summarize-only', action='store_true', help='rebuild summary/paired from test_runs.csv')
    a = ap.parse_args()
    os.environ.update(QR_EXP_DATA=a.data, QR_EXP_OUT=a.out, QR_WIDE_GRID='1' if a.wide_grid else '0')
    global DATA, OUT
    DATA, OUT = os.path.join(ROOT, 'data', a.data), os.path.join(ROOT, 'results', a.out)
    if a.wide_grid:
        widen()
    os.makedirs(OUT, exist_ok=True)
    conds = [(art, c) for art in a.artifacts for c in (PSF_CONDITIONS if art == 'motion' else ['-'])]
    t0 = time.time()

    if a.summarize_only:
        rows = list(csv.DictReader(open(os.path.join(OUT, 'test_runs.csv'))))
        for r in rows:
            r['single'], r['jit'], r['ms'] = int(r['single']), float(r['jit']), float(r['ms'])
        conds = [c for c in conds if any((r['artifact'], r['psf']) == c for r in rows)]
        report(rows, conds, t0)
        return

    # ---- 1. tune on dev (all severities pooled)
    jobs = [(art, c, name, p) for art, c in conds for name in REGISTRY[art] for p in grid(GRIDS[name])]
    print(f'tuning: {len(jobs)} (method, setting) pairs, OpenCV {cv2.__version__}', flush=True)
    best, dev_rows = {}, []
    with Pool(a.workers) as pool:
        for i, (art, c, name, p, tot, clean) in enumerate(pool.imap(tune_job, jobs, chunksize=2), 1):
            dev_rows.append(dict(artifact=art, psf=c, method=name, params=json.dumps(p),
                                 dev_score=round(tot, 3), dev_clean=round(clean, 3)))
            k = (art, c, name)
            if k not in best or (tot, clean) > best[k][0]:
                best[k] = ((tot, clean), p)
            if i % 100 == 0:
                print(f'  {i}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    write('dev_grid.csv', dev_rows)
    params = {f'{art}|{c}': {name: best[(art, c, name)][1] for name in REGISTRY[art]} for art, c in conds}
    n_dev = {f'{art}|{c}': len(load(art, 'dev')) for art, c in conds}
    for k, v in params.items():
        for name, p in v.items():
            print(f'  {k:20s} {name:20s} dev {best[tuple(k.split("|")) + (name,)][0][0]:6.2f}/{n_dev[k]}  {p}')
    json.dump(params, open(os.path.join(OUT, 'params.json'), 'w'), indent=1)

    # ---- 2. frozen evaluation on test
    tjobs = [(art, c, i, params[f'{art}|{c}']) for art, c in conds for i in range(len(load(art, 'test')))]
    print(f'testing: {len(tjobs)} images', flush=True)
    with Pool(a.workers) as pool:
        rows = [x for out in pool.imap(test_job, tjobs) for x in out]
    write('test_runs.csv', rows)
    report(rows, conds, t0)


def report(rows, conds, t0):
    summary, paired = summarize(rows, conds)
    write('summary.csv', summary); write('paired.csv', paired)

    for s in summary:
        lv = '  '.join(f'{k[:-4]}={v}' for k, v in s.items() if k.endswith('_pct') and k not in ('single_pct', 'jit_pct'))
        print(f'{s["artifact"]:9s} {s["psf"]:12s} {s["method"]:20s} {s["jit_pct"]:6.1f} [{s["ci_low"]:5.1f},{s["ci_high"]:5.1f}]  {lv}')
    print('\npaired (ours - other), jittered accuracy points, 95% CI over scenes; * = CI excludes 0')
    for p in paired:
        if '(ours) - None' not in p['comparison']:
            print(f'{p["artifact"]:9s} {p["psf"]:12s} {p["comparison"]:40s} {p["subset"]:9s} '
                  f'{p["diff_pct"]:+6.1f} [{p["ci_low"]:+6.1f},{p["ci_high"]:+6.1f}] {"*" if p["significant"] else ""}')
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
