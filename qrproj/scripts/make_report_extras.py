"""Extra figures for the final report.

  closeups : figures/final_artifact_closeups.png  -- QR close-ups of the real artifacts
  stress   : figures/final_stress.png             -- mixed-severity / stress-test comparison
                                                     (reads results/mixed_cv5 and results/stress_cv5)
Usage: python scripts/make_report_extras.py [closeups] [stress]
"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
REAL, FIG, RES = (os.path.join(ROOT, d) for d in ('data/real', 'figures', 'results'))
# same colours as the other final_* figures: unprocessed, baseline 1, baseline 2, ours
COL = {'None': '#a7a29c', 'b1': '#2f6fd6', 'b2': '#e0703a', 'ours': '#3aa877'}


def qr_crop(scene, cond, size=420, margin=60):
    """Crop around the QR found by the detector (detection only, no decoding)."""
    img = cv2.imread(os.path.join(REAL, f'{scene}_{cond}.jpg'))
    sc = 1280 / max(img.shape[:2])
    ok, pts = cv2.QRCodeDetector().detect(cv2.resize(img, None, fx=sc, fy=sc))
    p = pts.reshape(-1, 2) / sc if ok else np.array([[900, 1150], [1900, 2100]])
    x0, y0 = np.maximum(p.min(0) - margin, 0).astype(int)
    x1, y1 = (p.max(0) + margin).astype(int)
    return cv2.cvtColor(cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2RGB)


def closeups():
    panels = [('R10', 'clean', 'R10 clean'),
              ('R10', 'spatial', 'R10 droplets: flat drop'),
              ('R04', 'spatial', 'R04 droplets: bead + haze'),
              ('R10', 'motion', 'R10 motion: smooth streak'),
              ('R12', 'motion', 'R12 motion: double image'),
              ('R07', 'motion', 'R07 motion: bent streak'),
              ('R10', 'lowlight', 'R10 low light, as shot'),
              ('R10', 'lowlight*', 'R10 low light, stretched')]
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.1))
    for ax, (s, c, title) in zip(axes.ravel(), panels):
        im = qr_crop(s, c.rstrip('*'))
        if c.endswith('*'):          # display-only contrast stretch
            im = np.clip(im.astype(float) * 255 / np.percentile(im, 99.5), 0, 255).astype(np.uint8)
        ax.imshow(im)
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.8)
    out = os.path.join(FIG, 'final_artifact_closeups.png')
    fig.savefig(out, dpi=200)
    print('wrote', out)


def read(path):
    return list(csv.DictReader(open(path)))


def stress():
    mixed = read(os.path.join(RES, 'mixed_cv5', 'summary.csv'))
    stress_ = read(os.path.join(RES, 'stress_cv5', 'summary.csv'))

    def val(rows, art, method, col, psf='-'):
        for r in rows:
            if r['artifact'] == art and r['method'] == method and r['psf'] == psf:
                return float(r[col]) if r[col] not in ('', None) else np.nan
        return np.nan

    panels = [
        ('(a) Droplets, mixed severity', mixed, 'spatial', '-',
         ['None', 'USM', 'Laplacian', 'Local USM (ours)'],
         [('clean_pct', 'clean'), ('mild_pct', 'mild'), ('moderate_pct', 'moderate'), ('severe_pct', 'severe')]),
        ('(b) Motion, stress test (true PSF)', stress_, 'motion', 'exact',
         ['None', 'Wiener', 'RL', 'Smoothed RL (ours)'],
         [('noise_low_pct', 'low noise'), ('noise_mid_pct', 'mid noise'), ('noise_high_pct', 'high noise')]),
        ('(c) Low light, mixed severity', mixed, 'lowlight', '-',
         ['None', 'Gamma', 'CLAHE', 'CLAHE blend (ours)'],
         [('clean_pct', 'clean'), ('mild_pct', 'mild'), ('moderate_pct', 'moderate'), ('severe_pct', 'severe')]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[4, 3, 4]))
    for ax, (title, rows, art, psf, methods, groups) in zip(axes, panels):
        x = np.arange(len(groups))
        w = 0.2
        for i, (m, key) in enumerate(zip(methods, ['None', 'b1', 'b2', 'ours'])):
            ys = [val(rows, art, m, col, psf) for col, _ in groups]
            ax.bar(x + (i - 1.5) * w, ys, w, color=COL[key], label=m.replace(' (ours)', ' (ours)'))
        ax.set_xticks(x, [g for _, g in groups], fontsize=8.5)
        ax.set_ylim(0, 128)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(axis='y', labelsize=8)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e6e3df', lw=0.6)
        ax.set_axisbelow(True)
        ax.legend(fontsize=7, frameon=False, loc='upper center', ncol=2, handlelength=1.2,
                  columnspacing=0.8, borderaxespad=0.1)
    axes[0].set_ylabel('Re-scan accuracy (%)', fontsize=8.5)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    out = os.path.join(FIG, 'final_stress.png')
    fig.savefig(out, dpi=200)
    print('wrote', out)


if __name__ == '__main__':
    todo = sys.argv[1:] or ['closeups', 'stress']
    if 'closeups' in todo:
        closeups()
    if 'stress' in todo:
        stress()
