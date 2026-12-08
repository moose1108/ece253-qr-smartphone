"""Re-scan (jittered) accuracy of our re-tuned modified joint chain on the SYNTHETIC joint test split,
so it can sit next to the baseline re-tuned chain on the same metric (results/update_v2/numbers.json).
Parameters from results/joint_retuned_modified_params.json (chosen on joint dev; nothing re-tuned here).

    python scripts/jitter_joint_modified.py   -> results/jitter_joint_modified.json
"""
import sys, os, json
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
from qr253.data import motion_kernel
from qr253.jitter import versions, N_VERSIONS
from joint_retune import rows
from joint_retune_modified import chain

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
RM = json.load(open(os.path.join(RES, 'joint_retuned_modified_params.json')))
PRM = dict(alpha_max=RM['alpha_max'], n_iter=int(RM['n_iter']), clip=RM['clip'])


def job(a):
    order, (scene, var, msg, f, cf, L, ang) = a
    out = chain(PRM, motion_kernel(L, ang), order)(cv2.imread(f))
    det = cv2.QRCodeDetector()
    hits = sum((det.detectAndDecode(im)[0] or '') == msg for _, im, _ in versions(out))
    return order, scene, hits / N_VERSIONS


if __name__ == '__main__':
    test = rows('test')
    with Pool(8) as pool:
        res = pool.map(job, [(o, r) for o in ['P1', 'P2'] for r in test])
    rng = np.random.default_rng(0)
    out = {}
    for o in ['P1', 'P2']:
        per = {}
        for oo, s, v in res:
            if oo == o:
                per.setdefault(s, []).append(v)
        k = list(per)
        sums = np.array([sum(per[x]) for x in k]); cnt = np.array([len(per[x]) for x in k])
        idx = rng.integers(0, len(k), (4000, len(k)))
        m = sums[idx].sum(1) / cnt[idx].sum(1)
        out[f'{o} re-tuned (ours)'] = dict(n=int(cnt.sum()), acc=100 * sums.sum() / cnt.sum(),
                                           lo=100 * np.percentile(m, 2.5), hi=100 * np.percentile(m, 97.5))
    json.dump(out, open(os.path.join(RES, 'jitter_joint_modified.json'), 'w'), indent=1)
    print(out)
