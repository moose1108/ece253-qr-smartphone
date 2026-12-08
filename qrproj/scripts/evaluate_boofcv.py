"""Evaluate our methods on real photos from the BoofCV QR benchmark (V3).

Data:  data/boofcv/<category>/imageNNN.jpg + imageNNN.txt (four hand-labelled corners per QR code)
       Source: https://boofcv.org/index.php?title=Performance:QrCode  (qrcodes_v3.zip)
       P. Abeles, "Study of QR Code Scanning Performance in Different Environments. V3".

The BoofCV labels give QR *locations* only, not the decoded text. So this script reports
  * detection  : a labelled QR is detected if a returned quad overlaps it by > 10 % of the
                 labelled area (the same rule as BoofCV's evaluate_results_labeled.py)
  * decoded    : the matched detection returned a non-empty string (text NOT verified)
  * correct    : exact match with data/boofcv/messages.csv, only for QR codes whose message
                 has been filled in and marked verified=1 (see --make-template)

Parameters come from results/params.json (tuned on the synthetic dev scenes, never on these images).
Motion deconvolution needs a PSF, which is unknown for real photos, so Wiener / RL / smoothed RL
are only run when --motion-psf LENGTH,ANGLE is given (one fixed kernel for every image).

Usage
  python scripts/evaluate_boofcv.py                         # all four categories
  python scripts/evaluate_boofcv.py --categories blurred --motion-psf 9,0
  python scripts/evaluate_boofcv.py --make-template         # write messages_template.csv to label
"""
import sys, os, glob, json, csv, time, argparse
from collections import Counter
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import cv2
from qr253.methods import REGISTRY
from qr253.jitter import versions, N_VERSIONS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
DATA = os.path.join(ROOT, 'data', 'boofcv')
RES = os.path.join(ROOT, 'results')
CATEGORIES = ['nominal', 'blurred', 'brightness', 'shadows']
OVERLAP = 0.10          # BoofCV rule: intersection / labelled area > 0.1


# ----------------------------------------------------------------------------- labels
def parse_truth(path):
    """BoofCV label file: optional 'SETS' line, then 8 numbers (4 corners) per QR code."""
    quads, flat, sets = [], [], False
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('SETS'):
            sets = True
            continue
        vals = [float(v) for v in line.split()]
        if sets:
            quads.append(vals)
        else:
            flat.extend(vals)
    if not sets and flat:
        quads.append(flat)
    for q in quads:
        if len(q) != 8:
            raise ValueError(f'expected 4 corners in {path}: {q}')
    return [np.array(q, np.float32).reshape(4, 2) for q in quads]


def load_messages():
    """(category, image, qr_index) -> verified message, from data/boofcv/messages.csv if present."""
    path = os.path.join(DATA, 'messages.csv')
    if not os.path.exists(path):
        return {}
    out = {}
    for r in csv.DictReader(open(path, encoding='utf-8')):
        if r.get('verified', '').strip() == '1':
            out[(r['category'], r['image'], int(r['qr_index']))] = r['message']
    return out


# ----------------------------------------------------------------------------- matching
def _area(q):
    return abs(cv2.contourArea(q.astype(np.float32)))


def overlap_ratio(truth, found):
    """Intersection area / area of the labelled quad (convex hulls, as quads may be slightly concave)."""
    a = cv2.convexHull(truth.astype(np.float32))
    b = cv2.convexHull(found.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(a, b)
    at = _area(a)
    return inter / at if at > 0 else 0.0


_DETECTOR = None


def detect_all(img):
    """Fixed OpenCV QRCodeDetector, default settings, full image. Returns [(quad, text)]."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = cv2.QRCodeDetector()
    try:
        ok, texts, pts, _ = _DETECTOR.detectAndDecodeMulti(img)
    except cv2.error:
        ok = False
    if not ok or pts is None:
        return []
    return [(np.asarray(p, np.float32).reshape(4, 2), t or '') for p, t in zip(pts, texts)]


def match(truths, found):
    """For every labelled QR: (detected, text of best-overlapping detection). Plus #false positives."""
    used = [False] * len(found)
    rows = []
    for t in truths:
        best, best_r = None, OVERLAP
        for j, (q, _) in enumerate(found):
            r = overlap_ratio(t, q)
            if r > OVERLAP:
                used[j] = True
                if r >= best_r:
                    best, best_r = j, r
        rows.append((best is not None, found[best][1] if best is not None else ''))
    return rows, used.count(False)


# ----------------------------------------------------------------------------- methods
def load_params(path):
    """Accept the original params.json or the per-experiment format of run_mixed.py
    ({'spatial|-': {...}, 'motion|exact': {...}, 'lowlight|-': {...}})."""
    p = json.load(open(path))
    if 'spatial' in p:
        return p
    out = {}
    for key, v in p.items():
        art, cond = key.split('|')
        if art not in out or cond in ('-', 'small_error'):    # real PSF is never exact
            out[art] = v
    return out


def build_methods(params, motion_psf):
    methods = [('None', REGISTRY['spatial']['None'], {})]
    for art in ['spatial', 'lowlight']:
        for name, fn in REGISTRY[art].items():
            if name != 'None':
                methods.append((name, fn, dict(params[art][name])))
    if motion_psf is not None:
        from qr253.data import motion_kernel     # imported here: data.py needs the `qrcode` package
        k = motion_kernel(*motion_psf)
        for name, fn in REGISTRY['motion'].items():
            if name != 'None':
                methods.append((name, fn, dict(params['motion'][name], psf=k)))
    return methods


def run_image(args):
    cat, img_path, methods_spec, max_side, jitter = args
    params, motion_psf = methods_spec
    methods = build_methods(params, motion_psf)
    name = os.path.basename(img_path)
    img = cv2.imread(img_path)
    truths = parse_truth(img_path.rsplit('.', 1)[0] + '.txt')
    scale = 1.0
    if max_side and max(img.shape[:2]) > max_side:
        scale = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        truths = [t * scale for t in truths]
    out = []
    for mname, fn, kw in methods:
        t0 = time.perf_counter()
        proc = fn(img, **kw)
        dt = 1000 * (time.perf_counter() - t0)
        matched, n_fp = match(truths, detect_all(proc))
        # jittered decoding: original + 7 imperceptible copies of the processed image
        det_n = np.zeros(len(truths)); dec_n = np.zeros(len(truths)); n_ver = 0
        if jitter:
            for _, im, lf in versions(proc):
                res, _ = match([lf(t) for t in truths], detect_all(im))
                det_n += [d for d, _ in res]; dec_n += [bool(t) for _, t in res]; n_ver += 1
        for qi, (det, text) in enumerate(matched):
            row = dict(category=cat, image=name, qr_index=qi, method=mname,
                       detected=int(det), decoded=int(bool(text)), text=text,
                       false_pos_in_image=n_fp, time_ms=round(dt, 1),
                       height=img.shape[0], width=img.shape[1], scale=round(scale, 4))
            if jitter:
                row.update(detect_jit=round(det_n[qi] / n_ver, 4), decode_jit=round(dec_n[qi] / n_ver, 4))
            out.append(row)
    return out


# ----------------------------------------------------------------------------- reporting
def summarize(rows, messages):
    for r in rows:
        key = (r['category'], r['image'], r['qr_index'])
        r['labeled'] = int(key in messages)
        r['correct'] = int(key in messages and r['text'] == messages[key])
    base = {(r['category'], r['image'], r['qr_index']): r for r in rows if r['method'] == 'None'}
    groups = {}
    for r in rows:
        groups.setdefault((r['category'], r['method']), []).append(r)
    summary = []
    for cat in sorted({k[0] for k in groups}, key=lambda c: (CATEGORIES + [c]).index(c)):
        order = ['None'] + [m for a in ['spatial', 'lowlight', 'motion'] for m in REGISTRY[a] if m != 'None']
        cat_methods = sorted({m for (c, m) in groups if c == cat}, key=order.index)
        for m in cat_methods:
            g = groups[(cat, m)]
            b = [base[(r['category'], r['image'], r['qr_index'])] for r in g]
            n_lab = sum(r['labeled'] for r in g)
            jit = {}
            if 'decode_jit' in g[0]:
                jit = dict(detect_jit_pct=round(100 * np.mean([r['detect_jit'] for r in g]), 1),
                           decode_jit_pct=round(100 * np.mean([r['decode_jit'] for r in g]), 1),
                           decode_jit_none_pct=round(100 * np.mean([x['decode_jit'] for x in b]), 1))
            summary.append(dict(
                category=cat, method=m, n_images=len({r['image'] for r in g}), n_qr=len(g),
                detected=sum(r['detected'] for r in g),
                detect_rate=round(100 * sum(r['detected'] for r in g) / len(g), 1),
                det_fixed=sum(r['detected'] and not x['detected'] for r, x in zip(g, b)),
                det_broken=sum(x['detected'] and not r['detected'] for r, x in zip(g, b)),
                decoded=sum(r['decoded'] for r in g),
                decode_rate=round(100 * sum(r['decoded'] for r in g) / len(g), 1),
                dec_fixed=sum(r['decoded'] and not x['decoded'] for r, x in zip(g, b)),
                dec_broken=sum(x['decoded'] and not r['decoded'] for r, x in zip(g, b)),
                n_labeled=n_lab,
                correct=sum(r['correct'] for r in g) if n_lab else '',
                false_pos=sum(r['false_pos_in_image'] for r in g if r['qr_index'] == 0),
                median_ms=float(np.median([r['time_ms'] for r in g])), **jit))
    return summary


def write_template(rows):
    """One line per labelled QR code, with the most common non-empty decode as a suggestion.
    A person must check each suggestion (e.g. with a phone scanner) before setting verified=1."""
    sugg = {}
    for r in rows:
        if r['text']:
            sugg.setdefault((r['category'], r['image'], r['qr_index']), Counter())[r['text']] += 1
    keys = sorted({(r['category'], r['image'], r['qr_index']) for r in rows})
    path = os.path.join(DATA, 'messages_template.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['category', 'image', 'qr_index', 'suggested', 'n_methods_agree', 'message', 'verified'])
        for k in keys:
            c = sugg.get(k)
            top = c.most_common(1)[0] if c else ('', 0)
            w.writerow([*k, top[0], top[1], '', ''])
    print('wrote', path, '- fill in `message`, set verified=1, save as messages.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--categories', nargs='+', default=CATEGORIES)
    ap.add_argument('--motion-psf', default=None, help='LENGTH,ANGLE of one fixed line PSF, e.g. 9,0')
    ap.add_argument('--max-side', type=int, default=0, help='downscale so the longer side is at most this (0 = keep)')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--make-template', action='store_true', help='also write data/boofcv/messages_template.csv')
    ap.add_argument('--params', default=os.path.join(RES, 'params.json'),
                    help='parameter file: results/params.json (original) or results/<exp>/params.json')
    ap.add_argument('--out-prefix', default='boofcv', help='output files results/<prefix>_runs.csv, _summary.csv')
    ap.add_argument('--jitter', action='store_true',
                    help=f'also decode {N_VERSIONS - 1} imperceptible copies and report the average rate')
    a = ap.parse_args()

    params = load_params(a.params)
    psf = tuple(float(v) for v in a.motion_psf.split(',')) if a.motion_psf else None
    jobs = []
    for cat in a.categories:
        imgs = sorted(glob.glob(os.path.join(DATA, cat, '*.jpg')))
        if not imgs:
            print('no images for', cat)
        jobs += [(cat, p, (params, psf), a.max_side, a.jitter) for p in imgs]
    print(f'{len(jobs)} images, OpenCV {cv2.__version__}', flush=True)

    t0 = time.time()
    rows = []
    with Pool(a.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(run_image, jobs), 1):
            rows += out
            if i % 20 == 0 or i == len(jobs):
                print(f'  {i}/{len(jobs)} images ({time.time() - t0:.0f}s)', flush=True)

    rows.sort(key=lambda r: (r['category'], r['image'], r['qr_index'], r['method']))
    summary = summarize(rows, load_messages())
    os.makedirs(RES, exist_ok=True)
    for name, data in [(f'{a.out_prefix}_runs.csv', rows), (f'{a.out_prefix}_summary.csv', summary)]:
        with open(os.path.join(RES, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader(); w.writerows(data)
    if a.make_template:
        write_template(rows)

    jh = f' {"decoded, avg of %d" % N_VERSIONS:>19s}' if a.jitter else ''
    print(f'\n{"category":11s} {"method":20s} {"QR":>4s} {"detected":>12s} {"decoded":>12s} {"dec +/-":>8s}{jh} {"ms":>7s}')
    for s in summary:
        jc = f' {s["decode_jit_pct"]:18.1f}%' if a.jitter else ''
        print(f'{s["category"]:11s} {s["method"]:20s} {s["n_qr"]:4d} '
              f'{s["detected"]:4d} ({s["detect_rate"]:5.1f}%) {s["decoded"]:4d} ({s["decode_rate"]:5.1f}%) '
              f'{"+%d/-%d" % (s["dec_fixed"], s["dec_broken"]):>8s}{jc} {s["median_ms"]:7.0f}')
    print('\nNote: "decoded" = non-empty text, not checked against a verified message.')


if __name__ == '__main__':
    main()
