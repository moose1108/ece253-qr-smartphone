"""Figures for the final presentation / report: synthetic vs. real test results side by side,
real-photo examples, and the real dataset overview.

Needs results/real_runs.csv + results/real_outputs/ (evaluate_real.py), results/update_v2/numbers.json
(make_update_v2.py) and results/jitter_joint_modified.json (jitter_joint_modified.py).

    python scripts/make_final_figures.py   -> figures/final_*.png
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES, FIG, REAL = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'figures'), os.path.join(ROOT, 'data', 'real')
OUTS = os.path.join(RES, 'real_outputs')
INK, INK2, GRID, BG = '#0b0b0b', '#52514e', '#e4e3df', '#FBFBF8'
COL = ['#a8a69f', '#2a78d6', '#eb6834', '#1baf7a']          # unprocessed, baseline 1, baseline 2, ours
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 17, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'figure.facecolor': BG, 'axes.facecolor': BG, 'savefig.facecolor': BG})
SYN = json.load(open(os.path.join(RES, 'update_v2', 'numbers.json')))
SYN['joint_known'].update(json.load(open(os.path.join(RES, 'jitter_joint_modified.json'))))
rng = np.random.default_rng(0)

d = pd.read_csv(os.path.join(RES, 'real_runs.csv'), keep_default_na=False)
d['correct'] = d['correct'].astype(str).str.lower().eq('true')
T = d[d.split == 'test']


def real_stat(cond, method):
    v = T[(T.condition == cond) & (T.method == method)].jit_acc.values.astype(float)
    m = v[rng.integers(0, len(v), (4000, len(v)))].mean(1)
    return dict(acc=100 * v.mean(), lo=100 * np.percentile(m, 2.5), hi=100 * np.percentile(m, 97.5),
                single=int(T[(T.condition == cond) & (T.method == method)].correct.sum()), n=len(v))


def bars(ax, labels, stats, colors, title, ylabel=True):
    x = np.arange(len(labels))
    acc = [s['acc'] for s in stats]
    err = np.array([[s['acc'] - s['lo'] for s in stats], [s['hi'] - s['acc'] for s in stats]])
    ax.bar(x, acc, 0.62, color=colors, zorder=2)
    ax.errorbar(x, acc, yerr=err, fmt='none', ecolor=INK, capsize=5, lw=1.2, zorder=3)
    for xi, s in zip(x, stats):
        ax.text(xi, s['hi'] + 3, f"{s['acc']:.0f}%", ha='center', va='bottom', fontsize=18, fontweight='bold')
    ax.set_xticks(x, labels, fontsize=14.5)
    ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis='y', color=GRID, zorder=0)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.set_title(title, fontsize=19, color=INK, pad=12)
    if ylabel:
        ax.set_ylabel('Decode accuracy (%)\navg of 8 re-scans', fontsize=16)


def artifact_fig(fname, cond, syn_keys, methods, labels):
    """syn_keys: list of (numbers.json key, panel title); last panel = real test photos."""
    n = len(syn_keys) + 1
    fig, axs = plt.subplots(1, n, figsize=(5.4 * n, 4.8), sharey=True)
    for i, (k, title) in enumerate(syn_keys):
        bars(axs[i], labels, [SYN[k][m] for m in methods], COL, title, ylabel=(i == 0))
    bars(axs[-1], labels, [real_stat(cond, m) for m in methods], COL, 'Real phone photos (8 test)', ylabel=False)
    axs[-1].set_facecolor('#F1F0EA')
    fig.text(0.01, -0.03, 'Error bars: 95% bootstrap CI over the 8 test scenes.', fontsize=14, color=INK2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=170, bbox_inches='tight'); plt.close(fig)


def joint_fig():
    rows = [('None', 'Unprocessed', COL[0]),
            ('P1 baseline', 'P1 baselines, per-artifact', COL[1]), ('P2 baseline', 'P2 baselines, per-artifact', COL[1]),
            ('P1 modified', 'P1 ours, per-artifact', COL[3]), ('P2 modified', 'P2 ours, per-artifact', COL[3]),
            ('P1 re-tuned', 'P1 baselines, re-tuned', COL[2]), ('P2 re-tuned', 'P2 baselines, re-tuned', COL[2]),
            ('P1 re-tuned (ours)', 'P1 ours, re-tuned', COL[3]), ('P2 re-tuned (ours)', 'P2 ours, re-tuned', COL[3])]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True)
    for ax, (title, get) in zip(axs, [('Synthetic (48 test images)', lambda m: SYN['joint_known'][m]),
                                      ('Real phone photos (8 test)', lambda m: real_stat('joint', m))]):
        y = np.arange(len(rows))[::-1]
        st = [get(m) for m, _, _ in rows]
        acc = [s['acc'] for s in st]
        err = np.array([[s['acc'] - s['lo'] for s in st], [s['hi'] - s['acc'] for s in st]])
        ax.barh(y, acc, 0.66, color=[c for _, _, c in rows], zorder=2)
        ax.errorbar(acc, y, xerr=err, fmt='none', ecolor=INK, capsize=4, lw=1.1, zorder=3)
        for yi, s in zip(y, st):
            ax.text(s['hi'] + 2, yi, f"{s['acc']:.0f}%", va='center', fontsize=17)
        ax.set_yticks(y, [l for _, l, _ in rows], fontsize=16)
        ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis='x', color=GRID, zorder=0)
        for sp in ['top', 'right']:
            ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=19, color=INK, pad=12)
        ax.set_xlabel('Decode accuracy, avg of 8 re-scans (%)', fontsize=16)
    axs[1].set_facecolor('#F1F0EA')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'final_joint_bars.png'), dpi=170, bbox_inches='tight')
    plt.close(fig)


# ----------------------------------------------------------------------------- real photo examples
def qr_box(scene):
    """QR location from the scene's clean photo (same framing within a scene, roughly)."""
    im = cv2.imread(os.path.join(OUTS, f'{scene}_clean_None.jpg'))
    ok, pts = cv2.QRCodeDetector().detect(im)
    p = pts.reshape(-1, 2)
    return p.min(0), p.max(0), im.shape[:2]


def crop(img, scene, margin=0.9):
    (x0, y0), (x1, y1), (h, w) = qr_box(scene)
    s = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = s * (0.5 + margin)
    a, b = int(max(0, cy - r)), int(min(img.shape[0], cy + r))
    c, e = int(max(0, cx - r)), int(min(img.shape[1], cx + r))
    return img[a:b, c:e]


LABEL = {'correct': ('✓ decoded', '#169c4b'), 'detected_not_decoded': ('✗ found, not read', '#d23b2b'),
         'not_detected': ('✗ not detected', '#d23b2b'), 'wrong_message': ('✗ wrong text', '#d23b2b')}


def example_fig(fname, scene, cond, methods, titles, margin=0.9, brighten=False):
    fig, axs = plt.subplots(1, len(methods), figsize=(3.3 * len(methods), 3.9))
    for ax, m, t in zip(axs, methods, titles):
        f = f"{scene}_{cond}_{m.replace(' ', '_').replace('(', '').replace(')', '')}.jpg"
        im = crop(cv2.imread(os.path.join(OUTS, f)), scene, margin)
        if brighten and m == 'None':
            im = np.clip(im.astype(np.float32) * 255 / max(1, np.percentile(im, 99.5)), 0, 255).astype(np.uint8)
            t = t + '\n(brightened to show)'
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        r = T[(T.scene == scene) & (T.condition == cond) & (T.method == m)].iloc[0]
        lab, col = LABEL[r.outcome]
        ax.set_title(t, fontsize=17, color=INK)
        ax.set_xlabel(f"{lab}\n{int(round(8 * r.jit_acc))}/8 re-scans", fontsize=16, color=col, fontweight='bold')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=170, bbox_inches='tight'); plt.close(fig)


def dataset_fig():
    conds = ['clean', 'spatial', 'motion', 'lowlight', 'joint']
    names = ['Clean', 'Droplets on sleeve', 'Motion blur', 'Low light', 'All three']
    scene = 'R07'
    fig, axs = plt.subplots(1, 5, figsize=(15, 3.9))
    for ax, c, n in zip(axs, conds, names):
        im = cv2.imread(os.path.join(OUTS, f'{scene}_{c}_None.jpg'))
        im = crop(im, scene, margin=1.3)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(n, fontsize=13)
        r = T[(T.scene == scene) & (T.condition == c) & (T.method == 'None')].iloc[0]
        lab, col = LABEL[r.outcome]
        ax.set_xlabel(lab, fontsize=12, color=col, fontweight='bold')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'final_real_conditions_R07.png'), dpi=170, bbox_inches='tight')
    plt.close(fig)
    # the 8 test backgrounds (clean photos)
    tests = ['R03', 'R04', 'R06', 'R07', 'R08', 'R10', 'R11', 'R12']
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.4))
    for ax, s in zip(axs.ravel(), tests):
        im = cv2.imread(os.path.join(OUTS, f'{s}_clean_None.jpg'))
        h, w = im.shape[:2]
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(s, fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'final_real_test_scenes.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)


def main():
    artifact_fig('final_spatial_bars.png', 'spatial', [('spatial', 'Synthetic (64 test images)')],
                 ['None', 'USM', 'Laplacian', 'Local USM (ours)'], ['Unproc.', 'USM', 'Laplacian', 'Local USM\n(ours)'])
    artifact_fig('final_motion_bars.png', 'motion',
                 [('motion_known', 'Synthetic, true PSF'), ('motion_mismatch', 'Synthetic, PSF off 20% / 10°')],
                 ['None', 'Wiener', 'RL', 'Smoothed RL (ours)'], ['Unproc.', 'Wiener', 'RL', 'Smoothed\nRL (ours)'])
    artifact_fig('final_lowlight_bars.png', 'lowlight', [('lowlight', 'Synthetic (64 test images)')],
                 ['None', 'Gamma', 'CLAHE', 'CLAHE blend (ours)'], ['Unproc.', 'Gamma', 'CLAHE', 'CLAHE blend\n(ours)'])
    joint_fig()
    example_fig('final_spatial_example.png', 'R06', 'spatial', ['None', 'USM', 'Laplacian', 'Local USM (ours)'],
                ['Input (R06)', 'USM', 'Laplacian', 'Local USM (ours)'])
    example_fig('final_motion_example.png', 'R12', 'motion', ['None', 'Wiener', 'RL', 'Smoothed RL (ours)'],
                ['Input (R12)', 'Wiener', 'RL', 'Smoothed RL (ours)'], margin=1.3)
    example_fig('final_lowlight_example.png', 'R10', 'lowlight', ['None', 'Gamma', 'CLAHE', 'CLAHE blend (ours)'],
                ['Input (R10)', 'Gamma', 'CLAHE', 'CLAHE blend (ours)'], brighten=True)
    example_fig('final_joint_example.png', 'R04', 'joint', ['None', 'P1 re-tuned', 'P2 re-tuned', 'P2 re-tuned (ours)'],
                ['Input (R04)', 'P1 baselines,\nre-tuned', 'P2 baselines,\nre-tuned', 'P2 ours,\nre-tuned'],
                margin=1.1, brighten=True)
    dataset_fig()
    print('done')


if __name__ == '__main__':
    main()
