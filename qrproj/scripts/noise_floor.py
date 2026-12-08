"""Noise floor of the QR decoder: how often does the outcome flip under changes that should not matter?

Each *unprocessed* image is perturbed in ways a human would not notice (tiny rescale, 1-px shift,
JPEG re-save, 2 % brightness change) and decoded again with the same OpenCV detector.
If the decode result changes, that flip is decoder instability, not an effect of any method.

A preprocessing method should only be called helpful/harmful when its fixed/broken counts are
clearly larger than the flips measured here.

Usage
  python scripts/noise_floor.py boofcv       # data/boofcv, detectAndDecodeMulti + label matching
  python scripts/noise_floor.py synthetic    # synthetic test images, detectAndDecode vs known message
Writes results/noise_floor_<dataset>.csv (one row per QR x perturbation) and _summary.csv
"""
import sys, os, glob, csv, json
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from evaluate_boofcv import parse_truth, detect_all, match, DATA as BOOF, RES, ROOT, CATEGORIES
from qr253.jitter import versions, PERTURB

SYN = os.path.join(ROOT, 'data', 'synthetic')


def boofcv_job(args):
    cat, path = args
    img = cv2.imread(path)
    truths = parse_truth(path.rsplit('.', 1)[0] + '.txt')
    base, _ = match(truths, detect_all(img))
    rows = []
    for pname, im, lf in list(versions(img))[1:]:
        res, _ = match([lf(q) for q in truths], detect_all(im))
        for k, ((_, b), (_, r)) in enumerate(zip(base, res)):
            rows.append(dict(group=cat, image=os.path.basename(path), qr_index=k, perturbation=pname,
                             base_ok=int(bool(b)), pert_ok=int(bool(r))))
    return rows


_SINGLE = None


def synthetic_job(args):
    global _SINGLE
    if _SINGLE is None:
        _SINGLE = cv2.QRCodeDetector()
    art, f, msg = args
    img = cv2.imread(os.path.join(SYN, f))
    b = _SINGLE.detectAndDecode(img)[0] == msg
    return [dict(group=art, image=os.path.basename(f), qr_index=0, perturbation=p,
                 base_ok=int(b), pert_ok=int(_SINGLE.detectAndDecode(im)[0] == msg))
            for p, im, _ in list(versions(img))[1:]]


def summarize(rows):
    out = []
    for g in sorted({r['group'] for r in rows}, key=lambda x: (CATEGORIES + ['spatial', 'motion', 'lowlight', 'joint', x]).index(x)):
        G = [r for r in rows if r['group'] == g]
        qrs = sorted({(r['image'], r['qr_index']) for r in G})
        base = {(r['image'], r['qr_index']): r['base_ok'] for r in G}
        per_p = {}
        for r in G:
            per_p.setdefault(r['perturbation'], []).append(r)
        fixed = [sum(r['pert_ok'] and not r['base_ok'] for r in v) for v in per_p.values()]
        broken = [sum(r['base_ok'] and not r['pert_ok'] for r in v) for v in per_p.values()]
        counts = [sum(r['pert_ok'] for r in v) for v in per_p.values()]
        unstable = sum(any(r['pert_ok'] != r['base_ok'] for r in G if (r['image'], r['qr_index']) == q) for q in qrs)
        out.append(dict(group=g, n_qr=len(qrs), base_ok=sum(base.values()),
                        ok_min=min(counts), ok_max=max(counts),
                        fixed_mean=round(np.mean(fixed), 1), fixed_max=max(fixed),
                        broken_mean=round(np.mean(broken), 1), broken_max=max(broken),
                        unstable_qr=unstable, unstable_pct=round(100 * unstable / len(qrs), 1)))
    return out


def main():
    ds = sys.argv[1] if len(sys.argv) > 1 else 'boofcv'
    if ds == 'boofcv':
        jobs = [(c, p) for c in CATEGORIES for p in sorted(glob.glob(os.path.join(BOOF, c, '*.jpg')))]
        fn = boofcv_job
    else:
        man = [r for r in csv.DictReader(open(os.path.join(SYN, 'manifest.csv'))) if r['split'] == 'test']
        jobs = [(r['artifact'], r['file'], r['message']) for r in man]
        fn = synthetic_job
    print(f'{ds}: {len(jobs)} images x {len(PERTURB)} perturbations, OpenCV {cv2.__version__}', flush=True)
    with Pool(4) as pool:
        rows = [x for out in pool.imap_unordered(fn, jobs) for x in out]
    rows.sort(key=lambda r: (r['group'], r['image'], r['qr_index'], r['perturbation']))
    summ = summarize(rows)
    for name, data in [(f'noise_floor_{ds}.csv', rows), (f'noise_floor_{ds}_summary.csv', summ)]:
        with open(os.path.join(RES, name), 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    print(f'\n{"group":11s} {"QR":>4s} {"base":>5s} {"range":>9s} {"fixed avg/max":>14s} {"broken avg/max":>15s} {"unstable QR":>13s}')
    for s in summ:
        print(f'{s["group"]:11s} {s["n_qr"]:4d} {s["base_ok"]:5d} {s["ok_min"]:4d}-{s["ok_max"]:<4d} '
              f'{s["fixed_mean"]:8.1f}/{s["fixed_max"]:<5d} {s["broken_mean"]:9.1f}/{s["broken_max"]:<5d} '
              f'{s["unstable_qr"]:5d} ({s["unstable_pct"]:4.1f}%)')


if __name__ == '__main__':
    main()
