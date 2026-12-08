"""Summary of the real smartphone photos (results/real_runs.csv from evaluate_real.py).

Scores are reported on the 8 TEST scenes only (R03, R04, R06, R07, R08, R10, R11, R12); the 4 dev scenes
were used to calibrate the capture strength and to pick the motion kernels, so they are listed separately
for reference and never counted in the headline numbers.

Per condition x method:
  correct   single decode of the output (exact message), out of 8 test photos
  jit       mean re-scan accuracy in % (8 jittered decodes per output, qr253/jitter.py),
            95 % bootstrap interval over the 8 test photos (one photo per scene)
  fixed / broken   photos where the single decode changes from wrong->right / right->wrong vs. None
Paired differences (ours - each baseline, re-scan accuracy) with a 95 % bootstrap interval.

    python scripts/summarize_real.py      -> results/real_summary.csv, results/real_paired.csv + stdout
"""
import os, numpy as np, pandas as pd
RES = os.path.join(os.path.dirname(__file__), '..', 'results')
d = pd.read_csv(os.path.join(RES, 'real_runs.csv'), keep_default_na=False)
for c in ['detected', 'correct']:
    d[c] = d[c].astype(str).str.lower().eq('true')
d['jit_acc'] = d['jit_acc'].astype(float)
rng = np.random.default_rng(0)


def boot_ci(v, n=4000):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)


out = []
for (split, cond), g in d.groupby(['split', 'condition'], sort=False):
    raw = g[g.method == 'None'].set_index('scene').correct
    for m, gm in g.groupby('method', sort=False):
        c = gm.set_index('scene').correct
        oc = gm.outcome.value_counts()
        lo, hi = boot_ci(gm.jit_acc)
        out.append(dict(split=split, condition=cond, method=m, n=len(gm), correct=int(c.sum()),
                        jit=round(100 * gm.jit_acc.mean(), 1), jit_lo=round(lo, 1), jit_hi=round(hi, 1),
                        detected=int(gm.detected.sum()),
                        fixed=int(((~raw.reindex(c.index)) & c).sum()),
                        broken=int((raw.reindex(c.index) & ~c).sum()),
                        not_detected=int(oc.get('not_detected', 0)),
                        detected_not_decoded=int(oc.get('detected_not_decoded', 0)),
                        wrong_message=int(oc.get('wrong_message', 0)),
                        median_ms=round(gm.time_ms.median(), 1),
                        scenes_correct=' '.join(sorted(gm[gm.correct].scene))))
s = pd.DataFrame(out)
s.to_csv(os.path.join(RES, 'real_summary.csv'), index=False)

PAIRS = {'spatial': ('Local USM (ours)', ['USM', 'Laplacian', 'None']),
         'motion': ('Smoothed RL (ours)', ['Wiener', 'RL', 'None']),
         'lowlight': ('CLAHE blend (ours)', ['Gamma', 'CLAHE', 'None']),
         'joint': ('P1 re-tuned (ours)', ['P1 re-tuned', 'P2 re-tuned', 'None'])}
pr = []
t = d[d.split == 'test']
for cond, (ours, bases) in PAIRS.items():
    w = t[t.condition == cond].pivot_table(index='scene', columns='method', values='jit_acc')
    for b in bases:
        if ours in w and b in w:
            diff = (w[ours] - w[b]).values
            lo, hi = boot_ci(diff)
            pr.append(dict(condition=cond, ours=ours, vs=b, diff=round(100 * diff.mean(), 1),
                           lo=round(lo, 1), hi=round(hi, 1)))
p = pd.DataFrame(pr)
p.to_csv(os.path.join(RES, 'real_paired.csv'), index=False)

pd.set_option('display.width', 250, 'display.max_colwidth', 50)
cols = ['condition', 'method', 'n', 'correct', 'jit', 'jit_lo', 'jit_hi', 'detected', 'fixed', 'broken',
        'not_detected', 'detected_not_decoded', 'wrong_message', 'median_ms', 'scenes_correct']
print('=== TEST scenes (headline) ===')
print(s[s.split == 'test'][cols].to_string(index=False))
print('\n=== paired, re-scan accuracy, ours - other (95% CI over test photos) ===')
print(p.to_string(index=False))
print('\n=== dev scenes (calibration only, not scored) ===')
print(s[s.split == 'dev'][['condition', 'method', 'n', 'correct', 'jit', 'scenes_correct']].to_string(index=False))
print('\n=== per-photo re-scan accuracy (x/8), test ===')
print((8 * t.pivot_table(index=['condition', 'method'], columns='scene', values='jit_acc', sort=False))
      .round().astype(int).to_string())
