"""Re-evaluate the synthetic TEST split with jittered decoding (frozen parameters, nothing re-tuned).

For every test image and method, the restored image is decoded as-is plus 7 imperceptibly changed
copies (qr253/jitter.py); the per-image score is the fraction of the 8 decodes that return the
exact message. Reported per method:
  single   : exact-decode count from the original image only (the number used so far)
  jit_acc  : mean jittered accuracy in %, with a 95 % bootstrap interval over the 8 test SCENES
             (scenes, not images, are resampled because the variants of one scene are correlated)

Uses results/params.json and results/joint_retuned_params.json; does NOT overwrite the original
results. Writes results/jitter_test_runs.csv and results/jitter_summary.csv.

Usage: python scripts/evaluate_jitter_synthetic.py [--workers 4]
"""
import sys, os, csv, json, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
from qr253.methods import REGISTRY, pipeline, laplacian_sharpen, wiener, clahe
from qr253.data import motion_kernel
from qr253.jitter import versions, N_VERSIONS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DATA = os.path.join(ROOT, 'data', 'synthetic')
RES = os.path.join(ROOT, 'results')
P = json.load(open(os.path.join(RES, 'params.json')))
_retuned_path = os.path.join(RES, 'joint_retuned_params.json')
RETUNED = json.load(open(_retuned_path)) if os.path.exists(_retuned_path) else None
_DET = None


def decode_text(img):
    global _DET
    if _DET is None:
        _DET = cv2.QRCodeDetector()       # default settings, never changed
    try:
        return _DET.detectAndDecode(img)[0] or ''
    except cv2.error:
        return ''


def score(img, msg):
    """(single exact decode on the original, fraction exact over all jittered versions)"""
    ok = [decode_text(im) == msg for _, im, _ in versions(img)]
    return int(ok[0]), sum(ok) / len(ok)


def psf_for(p, mode):
    L, a = p['length'], p['angle']
    return motion_kernel(L * 1.2, a + 10) if mode == 'mismatch' else motion_kernel(L, a)


def methods_for(art, p):
    """[(kernel_mode, method_name, callable)] for one test image."""
    out = []
    if art in ('spatial', 'lowlight'):
        for name, fn in REGISTRY[art].items():
            out.append(('known', name, lambda im, fn=fn, kw=P[art][name]: fn(im, **kw)))
    elif art == 'motion':
        for mode in ('known', 'mismatch'):
            k = psf_for(p, mode)
            for name, fn in REGISTRY['motion'].items():
                kw = dict(P['motion'][name], **({} if name == 'None' else {'psf': k}))
                out.append((mode, name, lambda im, fn=fn, kw=kw: fn(im, **kw)))
    else:   # joint
        fns = {**REGISTRY['spatial'], **REGISTRY['motion'], **REGISTRY['lowlight']}
        for mode in ('known', 'mismatch'):
            k = psf_for(p, mode)
            out.append((mode, 'None', lambda im: im))
            for set_name, chosen in P['_joint_sets'].items():
                S = (fns[chosen['spatial']], P['spatial'][chosen['spatial']])
                M = (fns[chosen['motion']], dict(P['motion'][chosen['motion']], psf=k))
                L = (fns[chosen['lowlight']], P['lowlight'][chosen['lowlight']])
                for order in ('P1', 'P2'):
                    out.append((mode, f'{order} {set_name}', pipeline(order, S, M, L)))
            if RETUNED is not None:
                c = RETUNED['c']
                S = (laplacian_sharpen, dict(c=c, pre_sigma=1.0)) if c > 0 else (REGISTRY['spatial']['None'], {})
                M = (wiener, dict(psf=k, K=RETUNED['K']))
                L = (clahe, dict(clip=RETUNED['clip'], tiles=4))
                for order in ('P1', 'P2'):
                    out.append((mode, f'{order} re-tuned', pipeline(order, S, M, L)))
    return out


def job(r):
    p = json.loads(r['params'])
    img = cv2.imread(os.path.join(DATA, r['file']))
    rows = []
    for mode, name, fn in methods_for(r['artifact'], p):
        single, jit = score(fn(img), r['message'])
        rows.append(dict(artifact=r['artifact'], kernel=mode, scene=r['scene'], variant=r['variant'],
                         method=name, single=single, jit_acc=round(jit, 4)))
    return rows


def scene_bootstrap(per_scene, n_boot=2000, seed=0):
    """95 % interval of the mean accuracy, resampling whole scenes with replacement."""
    rng = np.random.default_rng(seed)
    scenes = list(per_scene)
    sums = np.array([per_scene[s][0] for s in scenes]); cnts = np.array([per_scene[s][1] for s in scenes])
    idx = rng.integers(0, len(scenes), (n_boot, len(scenes)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarize(rows):
    order = {}
    for r in rows:
        order.setdefault((r['artifact'], r['kernel']), [])
        if r['method'] not in order[(r['artifact'], r['kernel'])]:
            order[(r['artifact'], r['kernel'])].append(r['method'])
    out = []
    for art in ('spatial', 'motion', 'lowlight', 'joint'):
        for mode in ('known', 'mismatch'):
            for m in sorted(order.get((art, mode), []), key=lambda x: x != 'None'):
                g = [r for r in rows if r['artifact'] == art and r['kernel'] == mode and r['method'] == m]
                per_scene = {}
                for r in g:
                    s = per_scene.setdefault(r['scene'], [0.0, 0])
                    s[0] += r['jit_acc']; s[1] += 1
                lo, hi = scene_bootstrap(per_scene)
                out.append(dict(artifact=art, kernel=mode, method=m, n=len(g),
                                single=sum(r['single'] for r in g),
                                single_pct=round(100 * sum(r['single'] for r in g) / len(g), 1),
                                jit_acc_pct=round(100 * np.mean([r['jit_acc'] for r in g]), 1),
                                ci_low=round(100 * lo, 1), ci_high=round(100 * hi, 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    man = [r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv'))) if r['split'] == 'test']
    print(f'{len(man)} test images, {N_VERSIONS} decodes per output, OpenCV {cv2.__version__}', flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(job, man), 1):
            rows += out
            if i % 40 == 0 or i == len(man):
                print(f'  {i}/{len(man)}', flush=True)
    rows.sort(key=lambda r: (r['artifact'], r['kernel'], r['scene'], r['variant'], r['method']))
    summ = summarize(rows)
    for name, data in [('jitter_test_runs.csv', rows), ('jitter_summary.csv', summ)]:
        with open(os.path.join(RES, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f'\n{"artifact":9s} {"kernel":9s} {"method":20s} {"n":>3s} {"single":>12s} {"jittered avg [95% CI over scenes]":>36s}')
    for s in summ:
        print(f'{s["artifact"]:9s} {s["kernel"]:9s} {s["method"]:20s} {s["n"]:3d} '
              f'{s["single"]:4d} ({s["single_pct"]:5.1f}%) {s["jit_acc_pct"]:12.1f}%  [{s["ci_low"]:5.1f}, {s["ci_high"]:5.1f}]')


if __name__ == '__main__':
    main()
