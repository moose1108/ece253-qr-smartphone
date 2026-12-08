"""Summary tables from results/test_runs.csv -> results/summary_*.csv and stdout."""
import os, pandas as pd
RES = os.path.join(os.path.dirname(__file__), '..', 'results')
d = pd.read_csv(os.path.join(RES, 'test_runs.csv'), keep_default_na=False)
out = []
for (art, ker), g in d.groupby(['artifact', 'kernel'], sort=False):
    raw = g[g.method == 'None'].set_index(['scene', 'variant']).correct
    for m, gm in g.groupby('method', sort=False):
        c = gm.set_index(['scene', 'variant']).correct
        out.append(dict(artifact=art, kernel=ker, method=m, n=len(gm), correct=int(c.sum()),
                        acc=round(100 * c.mean(), 1), detected=round(100 * gm.detected.mean(), 1),
                        fixed=int(((~raw) & c).sum()), broken=int((raw & ~c).sum()),
                        psnr=round(gm.psnr.mean(), 2), ssim=round(gm.ssim.mean(), 3),
                        median_ms=round(gm.time_ms.median(), 1)))
s = pd.DataFrame(out)
s.to_csv(os.path.join(RES, 'summary.csv'), index=False)
pd.set_option('display.width', 200)
print(s.to_string(index=False))
for art in ['spatial', 'motion', 'lowlight', 'joint']:
    g = d[(d.artifact == art) & (d.kernel == 'known')]
    t = g.pivot_table(index='variant', columns='method', values='correct', aggfunc='sum')
    print('\n', art, 'correct per variant (of 8 scenes)'); print(t.to_string())
    o = g.groupby(['method', 'outcome']).size().unstack(fill_value=0); print(o.to_string())
