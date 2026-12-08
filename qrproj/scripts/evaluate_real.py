"""Evaluate the real smartphone photos with the parameters frozen on the dev split.

    python scripts/evaluate_real.py --check-clean       # pilot: do all clean photos decode?
    python scripts/evaluate_real.py                     # full run -> results/real_runs.csv

Expects data/real/metadata.csv (from kit/real_metadata_template.csv) and the photos in data/real/.
Photos are resized so the longer side is --max-side pixels (motion kernels are defined at that scale).
For motion blur the true PSF is unknown: we use a small bank of line kernels and keep the K kernels
that decode best with Wiener on the dev scenes; Wiener, RL and Smoothed RL all use this same shared
bank (also inside the joint pipelines). At test time each kernel is tried and the first decoded string is
kept (the decoder, not the ground truth, decides), and the result is then compared with the truth.

Besides the single decode (`correct`), every output is also re-scanned with the 8 jittered copies of
qr253/jitter.py (`jit_acc` = fraction of the 8 decodes that return the exact message), the same metric
as the synthetic results on the slides. Outputs are saved to results/real_outputs/ for the figures.
"""
import sys, os, csv, json, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
from qr253.data import motion_kernel
from qr253.methods import REGISTRY, pipeline
from qr253.evaluate import run_one, decode
from qr253.jitter import versions, N_VERSIONS

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL_BANK = [(L, a) for L in [5, 9, 13, 17] for a in [0, 45, 90, 135]]
MOTION_METHODS = ['Wiener', 'RL', 'Smoothed RL (ours)']
G = {}            # per-process state: args, params, chosen kernels


def load(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    s = G['args'].max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def multi_kernel(fn, params, kernels):
    def run(img):
        last = None
        for L, a in kernels:
            out = fn(img, psf=motion_kernel(L, a), **params)
            if decode(out)[1]:
                return out
            last = out
        return last
    return run


def jit_acc(img, truth):
    det = cv2.QRCodeDetector()
    hits = 0
    for _, im, _ in versions(img):
        try:
            hits += (det.detectAndDecode(im)[0] or '') == truth
        except cv2.error:
            pass
    return hits / N_VERSIONS


def methods_for(cond):
    P, ck, res = G['P'], G['kernels'], os.path.dirname(G['args'].params)
    todo = []
    if cond in ('clean', 'spatial', 'motion', 'lowlight', 'joint'):
        todo.append(('None', REGISTRY['spatial']['None'], {}))
    if cond == 'spatial':
        todo += [(m, f, P['spatial'][m]) for m, f in REGISTRY['spatial'].items() if m != 'None']
    if cond == 'lowlight':
        todo += [(m, f, P['lowlight'][m]) for m, f in REGISTRY['lowlight'].items() if m != 'None']
    if cond == 'motion':
        todo += [(m, multi_kernel(REGISTRY['motion'][m], P['motion'][m], ck[m]), {}) for m in MOTION_METHODS]
    if cond == 'joint':
        fns = {**REGISTRY['spatial'], **REGISTRY['motion'], **REGISTRY['lowlight']}
        for set_name, ch in P['_joint_sets'].items():
            mk = ck[ch['motion']][0]
            S = (fns[ch['spatial']], P['spatial'][ch['spatial']])
            M = (fns[ch['motion']], dict(P['motion'][ch['motion']], psf=motion_kernel(*mk)))
            L = (fns[ch['lowlight']], P['lowlight'][ch['lowlight']])
            for order in ['P1', 'P2']:
                todo.append((f'{order} {set_name}', pipeline(order, S, M, L), {}))
        rp_path = os.path.join(res, 'joint_retuned_params.json')
        if os.path.exists(rp_path):          # strengths re-tuned on the joint dev images
            RP = json.load(open(rp_path))
            mk = ck['Wiener'][0]
            S = (REGISTRY['spatial']['Laplacian'], dict(c=RP['c'], pre_sigma=1.0))
            M = (REGISTRY['motion']['Wiener'], dict(psf=motion_kernel(*mk), K=RP['K']))
            L = (REGISTRY['lowlight']['CLAHE'], dict(clip=RP['clip'], tiles=4))
            for order in ['P1', 'P2']:
                todo.append((f'{order} re-tuned', pipeline(order, S, M, L), {}))
        rpm_path = os.path.join(res, 'joint_retuned_modified_params.json')
        if os.path.exists(rpm_path):         # our modified chain, re-tuned the same way (joint_retune_modified.py)
            RM = json.load(open(rpm_path))
            # Same PSF as the baseline re-tuned chain, so the two re-tuned sets differ only in the methods.
            mk = ck['Wiener'][0]
            S = ((REGISTRY['spatial']['Local USM (ours)'],
                  dict(sigma=RM['sigma'], alpha_min=RM['alpha_min'], alpha_max=RM['alpha_max']))
                 if RM['alpha_max'] > 0 else (REGISTRY['spatial']['None'], {}))
            M = (REGISTRY['motion']['Smoothed RL (ours)'],
                 dict(psf=motion_kernel(*mk), n_iter=int(RM['n_iter']), smooth_sigma=RM['smooth_sigma']))
            L = (REGISTRY['lowlight']['CLAHE blend (ours)'],
                 dict(clip=RM['clip'], tiles=int(RM['tiles']), t_lo=RM['t_lo'], t_hi=RM['t_hi']))
            for order in ['P1', 'P2']:
                todo.append((f'{order} re-tuned (ours)', pipeline(order, S, M, L), {}))
    return todo


def init(state):
    G.update(state)


def process(r):
    img = load(r['path'])
    out_rows = []
    for name, fn, kw in methods_for(r['condition']):
        row, out = run_one(fn, kw, img, r['message'])
        out_rows.append(dict(scene=r['scene'], split=r['split'], condition=r['condition'], method=name,
                             detected=row['detected'], correct=row['correct'], outcome=row['outcome'],
                             jit_acc=round(jit_acc(out, r['message']), 4), time_ms=round(row['time_ms'], 1)))
        if G['args'].save_outputs:
            fn_out = f"{r['scene']}_{r['condition']}_{name.replace(' ', '_').replace('(', '').replace(')', '')}.jpg"
            cv2.imwrite(os.path.join(G['out_dir'], fn_out), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real', default=os.path.join(HERE, '..', 'data', 'real'))
    ap.add_argument('--params', default=os.path.join(HERE, '..', 'results', 'params.json'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'real_runs.csv'))
    ap.add_argument('--max-side', type=int, default=1280)
    ap.add_argument('--k-kernels', type=int, default=3)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--no-save-outputs', dest='save_outputs', action='store_false')
    ap.add_argument('--check-clean', action='store_true')
    args = ap.parse_args()
    G['args'] = args

    meta = list(csv.DictReader(open(os.path.join(args.real, 'metadata.csv'))))
    for r in meta:
        r['path'] = os.path.join(args.real, r['filename'])

    if args.check_clean:
        for r in meta:
            if r['condition'] == 'clean' and os.path.exists(r['path']):
                det, text = decode(load(r['path']))
                print(f"{r['scene']}  detected={det}  ok={text == r['message']}  '{text}'")
        return

    P = json.load(open(args.params))
    # ---- choose the kernel bank on dev motion photos only, ranked with Wiener and SHARED by all three
    # deconvolution methods. On the dev photos RL / Smoothed RL decode nothing with any kernel, so their own
    # ranking would be a pure tie-break; sharing one bank also means the methods differ only in the algorithm.
    dev_motion = [r for r in meta if r['split'] == 'dev' and r['condition'] == 'motion' and os.path.exists(r['path'])]
    dev_imgs = [(load(r['path']), r['message']) for r in dev_motion]
    scores = []
    for L, a in KERNEL_BANK:
        s = sum(decode(REGISTRY['motion']['Wiener'](img, psf=motion_kernel(L, a), **P['motion']['Wiener']))[1] == msg
                for img, msg in dev_imgs)
        scores.append((s, -L, (L, a)))
    shared = [k for _, _, k in sorted(scores, reverse=True)[:args.k_kernels]]
    kernels = {m: shared for m in MOTION_METHODS}
    print('kernels chosen on dev (Wiener ranking, shared):', shared,
          '| dev decodes per kernel:', [s for s, _, _ in sorted(scores, reverse=True)[:args.k_kernels]], flush=True)

    out_dir = os.path.join(os.path.dirname(args.out), 'real_outputs')
    os.makedirs(out_dir, exist_ok=True)
    state = dict(args=args, P=P, kernels=kernels, out_dir=out_dir)
    todo = [r for r in meta if os.path.exists(r['path'])]
    rows = []
    with Pool(args.workers, initializer=init, initargs=(state,)) as pool:
        for res in pool.imap_unordered(process, todo):
            for x in res:
                print(x['scene'], x['condition'], f"{x['method']:22s}", x['outcome'], x['jit_acc'], flush=True)
            rows += res
    order = {r['filename']: i for i, r in enumerate(meta)}
    rows.sort(key=lambda x: order[f"{x['scene']}_{x['condition']}.jpg"])
    fields = ['scene', 'split', 'condition', 'method', 'detected', 'correct', 'outcome', 'jit_acc', 'time_ms']
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(os.path.dirname(args.out), 'real_kernels.json'), 'w') as f:
        json.dump(dict(shared=shared, scores=[[s, k] for s, _, k in sorted(scores, reverse=True)]), f, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
