"""Tune the methods on real photos: BoofCV dev split -> frozen -> BoofCV test split.

Split   : every category is split by IMAGE, 40 % dev / 60 % test, fixed seed, saved to
          data/boofcv/split.csv (reused if it exists). Test images are never used for tuning.
Size    : every photo is downscaled so its longer side is at most 1600 px before anything
          else (phone scanners decode ~1080p preview frames, and it keeps tuning fast).
          'None' is evaluated at the same size, so all comparisons are like for like.
Tuning  : score = summed jittered decode rate (8 decodes, qr253/jitter.py) over the labelled
          QR codes of the dev images; ties -> higher score on 'nominal' (do no harm).
            sharpening methods (USM, Laplacian, Local USM) : dev of blurred + nominal
            low-light methods (Gamma, CLAHE, CLAHE blend)  : dev of brightness + shadows + nominal
          BoofCV has no droplet photos, so the sharpening methods are tuned on general blur.
          Motion deconvolution is skipped: real photos have no known PSF.
          'decoded' = non-empty text at a labelled QR location (messages are not labelled).
Test    : on the test split, compare None, the methods tuned here ('real'), and the same
          methods with the synthetic mixed-severity parameters ('synthetic', results/mixed).
          Paired differences use a bootstrap over test IMAGES.

Outputs : results/boofcv_tuned/{params.json, dev_grid.csv, test_runs.csv, summary.csv, paired.csv}
Usage   : python scripts/tune_boofcv.py [--workers 6] [--max-side 1600]
"""
import sys, os, csv, json, glob, itertools, argparse, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
from evaluate_boofcv import parse_truth, detect_all, match, DATA, RES, CATEGORIES
from qr253.methods import REGISTRY
from qr253.jitter import versions

OUT = os.path.join(RES, 'boofcv_tuned')
MAX_SIDE = int(os.environ.get('QR_MAX_SIDE', 1600))
DEV_FRAC, SEED = 0.4, 253
TUNE_ON = {'spatial': ['blurred', 'nominal'], 'lowlight': ['brightness', 'shadows', 'nominal']}

# pixel-scale parameters cover larger values than the synthetic grids (photos are bigger);
# every method can also reach a near no-op setting, so "do nothing" is a possible outcome
GRIDS = {
    'USM': dict(sigma=[1.0, 2.0, 4.0, 8.0], alpha=[0.25, 0.5, 1.0, 2.0, 4.0]),
    'Laplacian': dict(c=[0.1, 0.25, 0.5, 1.0, 2.0], pre_sigma=[0.0, 1.0, 2.0]),
    'Local USM (ours)': dict(sigma=[2.0, 4.0, 8.0], alpha_min=[0.0, 0.25, 0.5], alpha_max=[1.0, 2.0, 4.0]),
    'Gamma': dict(gamma=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
    'CLAHE': dict(clip=[1.0, 2.0, 4.0, 8.0], tiles=[4, 8, 16]),
    'CLAHE blend (ours)': dict(clip=[2.0, 4.0, 8.0], tiles=[4, 8, 16], t_lo=[0.02, 0.05, 0.10],
                               t_hi=[0.30, 0.60]),
}


# ------------------------------------------------------------------------------ data
def make_split():
    path = os.path.join(DATA, 'split.csv')
    if os.path.exists(path):
        return {(r['category'], r['image']): r['split'] for r in csv.DictReader(open(path))}
    rng = np.random.default_rng(SEED)
    split = {}
    for cat in CATEGORIES:
        imgs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(DATA, cat, '*.jpg')))
        dev = set(rng.choice(imgs, int(round(DEV_FRAC * len(imgs))), replace=False))
        split.update({(cat, im): 'dev' if im in dev else 'test' for im in imgs})
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['category', 'image', 'split'])
        w.writerows([[c, i, s] for (c, i), s in sorted(split.items())])
    return split


_CACHE = {}


def load(cat, name):
    key = (cat, name)
    if key not in _CACHE:
        img = cv2.imread(os.path.join(DATA, cat, name))
        truths = parse_truth(os.path.join(DATA, cat, name.rsplit('.', 1)[0] + '.txt'))
        s = MAX_SIDE / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            truths = [t * s for t in truths]
        _CACHE[key] = (img, truths)
    return _CACHE[key]


def jit_rates(img, truths):
    """Per labelled QR: fraction of the 8 jittered decodes that return text at its location."""
    hits = np.zeros(len(truths)); n = 0
    for _, im, lf in versions(img):
        res, _ = match([lf(t) for t in truths], detect_all(im))
        hits += [bool(t) for _, t in res]; n += 1
    return hits / n


def art_of(name):
    return next(a for a in ('spatial', 'lowlight') if name in REGISTRY[a])


# ------------------------------------------------------------------------------ jobs
def tune_job(args):
    name, params, items = args
    fn = REGISTRY[art_of(name)][name]
    tot, nom = 0.0, 0.0
    for cat, im in items:
        img, truths = load(cat, im)
        r = jit_rates(fn(img, **params), truths).sum()
        tot += r
        nom += r if cat == 'nominal' else 0.0
    return name, params, tot, nom


def test_job(args):
    cat, im, configs = args
    img, truths = load(cat, im)
    out = []
    for label, name, params in configs:
        fn = REGISTRY['spatial']['None'] if name == 'None' else REGISTRY[art_of(name)][name]
        t0 = time.perf_counter()
        proc = fn(img, **params)
        ms = 1000 * (time.perf_counter() - t0)
        for k, r in enumerate(jit_rates(proc, truths)):
            out.append(dict(category=cat, image=im, qr_index=k, tuned_on=label, method=name,
                            jit=round(float(r), 4), ms=round(ms, 1)))
    return out


# ------------------------------------------------------------------------------ report
def boot(per_img, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(per_img)
    s = np.array([np.sum(per_img[k]) for k in keys]); c = np.array([len(per_img[k]) for k in keys])
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def report(rows):
    summary, paired = [], []
    by = {(r['category'], r['image'], r['qr_index'], r['tuned_on'], r['method']): r['jit'] for r in rows}
    cfgs = list(dict.fromkeys((r['tuned_on'], r['method']) for r in rows))
    for cat in CATEGORIES:
        R = [r for r in rows if r['category'] == cat]
        if not R:
            continue
        qrs = sorted({(r['image'], r['qr_index']) for r in R})
        for lab, m in cfgs:
            v = [by[(cat, i, k, lab, m)] for i, k in qrs]
            per = {}
            for (i, _), x in zip(qrs, v):
                per.setdefault(i, []).append(x)
            lo, hi = boot(per)
            summary.append(dict(category=cat, tuned_on=lab, method=m, n_images=len(per), n_qr=len(qrs),
                                decode_pct=round(100 * np.mean(v), 1), ci_low=round(100 * lo, 1),
                                ci_high=round(100 * hi, 1)))
        pairs = [(('real', 'Local USM (ours)'), ('real', 'USM')), (('real', 'Local USM (ours)'), ('real', 'Laplacian')),
                 (('real', 'CLAHE blend (ours)'), ('real', 'CLAHE')), (('real', 'CLAHE blend (ours)'), ('real', 'Gamma'))]
        pairs += [((lab, m), ('-', 'None')) for lab, m in cfgs if m != 'None']
        pairs += [(('real', m), ('synthetic', m)) for lab, m in cfgs if lab == 'real']
        for a, b in pairs:
            per = {}
            for i, k in qrs:
                per.setdefault(i, []).append(by[(cat, i, k) + a] - by[(cat, i, k) + b])
            d = np.mean([x for v in per.values() for x in v]); lo, hi = boot(per)
            paired.append(dict(category=cat, comparison=f'{a[1]} [{a[0]}] - {b[1]} [{b[0]}]',
                               diff_pct=round(100 * d, 1), ci_low=round(100 * lo, 1), ci_high=round(100 * hi, 1),
                               significant=int(lo > 0 or hi < 0)))
    return summary, paired


def write(name, data):
    fields = list(dict.fromkeys(k for r in data for k in r))
    with open(os.path.join(OUT, name), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=''); w.writeheader(); w.writerows(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--max-side', type=int, default=1600)
    a = ap.parse_args()
    os.environ['QR_MAX_SIDE'] = str(a.max_side)
    global MAX_SIDE
    MAX_SIDE = a.max_side
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    split = make_split()
    dev = {art: [(c, i) for (c, i), s in sorted(split.items()) if s == 'dev' and c in cats]
           for art, cats in TUNE_ON.items()}
    test = [(c, i) for (c, i), s in sorted(split.items()) if s == 'test']
    print(f'split: {sum(s == "dev" for s in split.values())} dev / {len(test)} test images; '
          f'max side {MAX_SIDE}px; OpenCV {cv2.__version__}', flush=True)

    # ---- tune: one job per (method, setting) and dev image, so the pool stays busy
    jobs = [(name, p, [it]) for name, g in GRIDS.items()
            for p in (dict(zip(g, v)) for v in itertools.product(*g.values()))
            for it in dev[art_of(name)]]
    print(f'tuning: {len(jobs)} (setting, image) jobs', flush=True)
    agg = {}
    with Pool(a.workers) as pool:
        for i, (name, p, tot, nom) in enumerate(pool.imap_unordered(tune_job, jobs, chunksize=4), 1):
            k = (name, json.dumps(p, sort_keys=True))
            s = agg.setdefault(k, [0.0, 0.0]); s[0] += tot; s[1] += nom
            if i % 500 == 0:
                print(f'  {i}/{len(jobs)} ({time.time() - t0:.0f}s)', flush=True)
    dev_rows = [dict(method=n, params=p, dev_score=round(s[0], 3), dev_nominal=round(s[1], 3))
                for (n, p), s in agg.items()]
    write('dev_grid.csv', dev_rows)
    order = {n: [json.dumps(p, sort_keys=True) for p in (dict(zip(g, v)) for v in itertools.product(*g.values()))]
             for n, g in GRIDS.items()}
    tuned = {}
    for name in GRIDS:
        cand = [(agg[(name, p)][0], agg[(name, p)][1], -order[name].index(p), p) for p in order[name]]
        best = max(cand)
        tuned[name] = json.loads(best[3])
        print(f'  {name:20s} dev {best[0]:6.2f}  nominal {best[1]:6.2f}  {tuned[name]}', flush=True)
    json.dump(tuned, open(os.path.join(OUT, 'params.json'), 'w'), indent=1)

    # ---- test
    synth = json.load(open(os.path.join(RES, 'mixed', 'params.json')))
    configs = [('-', 'None', {})]
    configs += [('real', n, tuned[n]) for n in GRIDS]
    configs += [('synthetic', n, synth[f'{art_of(n)}|-'][n]) for n in GRIDS]
    print(f'testing: {len(test)} images x {len(configs)} configs', flush=True)
    with Pool(a.workers) as pool:
        rows = [x for out in pool.imap_unordered(test_job, [(c, i, configs) for c, i in test]) for x in out]
    rows.sort(key=lambda r: (r['category'], r['image'], r['qr_index'], r['tuned_on'], r['method']))
    write('test_runs.csv', rows)
    summary, paired = report(rows)
    write('summary.csv', summary); write('paired.csv', paired)

    print(f'\n{"category":11s} {"tuned on":10s} {"method":20s} {"decoded (avg of 8) [95% CI]":>30s}')
    for s in summary:
        print(f'{s["category"]:11s} {s["tuned_on"]:10s} {s["method"]:20s} '
              f'{s["decode_pct"]:6.1f} [{s["ci_low"]:5.1f}, {s["ci_high"]:5.1f}]  ({s["n_qr"]} QR / {s["n_images"]} img)')
    print('\npaired differences (percentage points), bootstrap over test images; * = CI excludes 0')
    for p in paired:
        print(f'{p["category"]:11s} {p["comparison"]:55s} {p["diff_pct"]:+6.1f} [{p["ci_low"]:+6.1f}, {p["ci_high"]:+6.1f}] '
              f'{"*" if p["significant"] else ""}')
    print(f'done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
