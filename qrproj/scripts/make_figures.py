"""All figures used in the update presentation -> figures/*.png"""
import sys, os, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, cv2, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qr253.methods import REGISTRY, pipeline, laplacian_sharpen, wiener, clahe
from qr253.data import motion_kernel
from qr253.evaluate import decode, outcome

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, '..', 'data', 'synthetic'); RES = os.path.join(HERE, '..', 'results')
FIG = os.path.join(HERE, '..', 'figures'); os.makedirs(FIG, exist_ok=True)
P = json.load(open(os.path.join(RES, 'params.json')))
SCENES = {s['scene']: s for s in json.load(open(os.path.join(DATA, 'scenes.json')))}
MAN = {(r['scene'], r['artifact'], r['variant']): r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))}
RUNS = pd.read_csv(os.path.join(RES, 'test_runs.csv'), keep_default_na=False)

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
GOOD, BAD = '#0ca30c', '#d03b3b'
COL = {'None': '#a8a69f', 0: '#2a78d6', 1: '#eb6834', 2: '#1baf7a'}   # neutral + categorical slots 1-3
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'figure.facecolor': '#FBFBF8', 'axes.facecolor': '#FBFBF8', 'savefig.facecolor': '#FBFBF8'})
LABEL = {'correct': 'decoded', 'not_detected': 'not detected', 'detected_not_decoded': 'found, not read',
         'wrong_message': 'wrong text'}


def crop(img, scene, half=0.85):
    s = SCENES[scene]; cx, cy = s['center']; h = int(half * s['side'])
    H, W = img.shape[:2]
    x0, y0 = int(max(0, min(W - 2 * h, cx - h))), int(max(0, min(H - 2 * h, cy - h)))
    return img[y0:y0 + 2 * h, x0:x0 + 2 * h]


def strip(items, scene, fname, msg, half=0.85, show_full=False):
    """items: list of (title, uint8 image). Shows crop + decode outcome under each."""
    n = len(items)
    fig, axs = plt.subplots(1, n, figsize=(3.1 * n, 3.75))
    for ax, (title, im) in zip(np.atleast_1d(axs), items):
        det, text = decode(im)
        oc = outcome(det, text, msg)
        view = im if show_full else crop(im, scene, half)
        ax.imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), interpolation='lanczos')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(title, fontsize=14, color=INK, pad=6)
        ok = oc == 'correct'
        ax.text(0.5, -0.07, ('✓ ' if ok else '✗ ') + LABEL[oc], transform=ax.transAxes, ha='center', va='top',
                fontsize=14, color=GOOD if ok else BAD, fontweight='bold')
    plt.tight_layout(w_pad=0.6)
    fig.savefig(os.path.join(FIG, fname), dpi=160, bbox_inches='tight'); plt.close(fig)


def load(scene, art, var):
    r = MAN[(scene, art, var)]
    return cv2.imread(os.path.join(DATA, r['file'])), json.loads(r['params']), r['message']


def bars(art, fname, kernel='known', title=None):
    g = RUNS[(RUNS.artifact == art) & (RUNS.kernel == kernel)]
    raw = g[g.method == 'None'].set_index(['scene', 'variant']).correct.astype(bool)
    methods = list(REGISTRY[art])
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, m in enumerate(methods):
        c = g[g.method == m].set_index(['scene', 'variant']).correct.astype(bool)
        acc = 100 * c.mean()
        col = COL['None'] if m == 'None' else COL[i - 1]
        ax.bar(i, acc, width=0.62, color=col, zorder=3)
        ax.text(i, acc + 2, f'{acc:.0f}%', ha='center', va='bottom', fontsize=15, color=INK, fontweight='bold')
        ax.text(i, acc + 9.5, f'{int(c.sum())}/{len(c)}', ha='center', va='bottom', fontsize=11, color=INK2)
        if m != 'None':
            ax.text(i, -27, f'+{int(((~raw) & c).sum())} fixed\n−{int((raw & ~c).sum())} broken',
                    ha='center', va='top', fontsize=10.5, color=INK2)
    ax.set_xticks(range(len(methods)), ['Unprocessed' if m == 'None' else m.replace(' (ours)', '\n(ours)')
                                        for m in methods])
    ax.set_ylim(0, 118); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel('Exact decode accuracy (%)')
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    if title:
        ax.set_title(title, fontsize=13, color=INK2, loc='left')
    plt.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=160, bbox_inches='tight'); plt.close(fig)


def run(art, name, img, extra=None):
    kw = dict(P[art][name]); kw.update(extra or {})
    return REGISTRY[art][name](img, **kw)


# ------------------------------------------------------------ overview of the artifacts
sc = 'S08'
clean = cv2.imread(os.path.join(DATA, 'clean', sc + '.png'))
msg = SCENES[sc]['message']
strip([('Clean', clean), ('Droplet blur', load(sc, 'spatial', 'center_s3.5')[0]),
       ('Motion blur', load(sc, 'motion', 'L12_a0')[0]), ('Low light', load(sc, 'lowlight', 'half_0.02')[0]),
       ('All three', load(sc, 'joint', 'j0')[0])], sc, 'fig_overview.png', msg, half=1.1)

# ------------------------------------------------------------ per-artifact examples
for art, sc, var in [('spatial', 'S10', 'center_s3.0'), ('motion', 'S11', 'L12_a0'), ('lowlight', 'S08', 'half_0.02')]:
    img, prm, msg = load(sc, art, var)
    extra = {'psf': motion_kernel(prm['length'], prm['angle'])} if art == 'motion' else None
    items = [('Input', img)] + [(m, run(art, m, img, extra)) for m in REGISTRY[art] if m != 'None']
    strip(items, sc, f'fig_{art}_example.png', msg, half=0.95 if art != 'lowlight' else 1.2)
    bars(art, f'fig_{art}_bars.png')

# failure example for spatial (droplet over a finder pattern)
img, prm, msg = load('S07', 'spatial', 'finder_s3.5')
strip([('Input', img), ('Local USM (ours)', run('spatial', 'Local USM (ours)', img))], 'S07',
      'fig_spatial_failure.png', msg, half=0.95)

# motion: kernel mismatch example
img, prm, msg = load('S07', 'motion', 'L12_a45')
k_true = motion_kernel(prm['length'], prm['angle'])
k_bad = motion_kernel(prm['length'] * 1.2, prm['angle'] + 10)
strip([('Input', img), ('RL, true PSF', run('motion', 'RL', img, {'psf': k_true})),
       ('RL, PSF off', run('motion', 'RL', img, {'psf': k_bad})),
       ('Smoothed RL, PSF off', run('motion', 'Smoothed RL (ours)', img, {'psf': k_bad}))],
      'S07', 'fig_motion_mismatch.png', msg, half=0.95)

# motion: known vs mismatched PSF grouped bars
g = RUNS[RUNS.artifact == 'motion']
methods = list(REGISTRY['motion'])
fig, ax = plt.subplots(figsize=(7.6, 4.4))
w = 0.2
for gi, ker in enumerate(['known', 'mismatch']):
    for i, m in enumerate(methods):
        acc = 100 * g[(g.kernel == ker) & (g.method == m)].correct.astype(bool).mean()
        x = gi + (i - 1.5) * (w + 0.02)
        ax.bar(x, acc, width=w, color=COL['None'] if m == 'None' else COL[i - 1], zorder=3,
               label=('Unprocessed' if m == 'None' else m) if gi == 0 else None)
        ax.text(x, acc + 1.5, f'{acc:.0f}', ha='center', va='bottom', fontsize=12, color=INK)
ax.set_xticks([0, 1], ['True PSF', 'PSF off by +20% length, +10°'])
ax.set_ylim(0, 112); ax.set_ylabel('Exact decode accuracy (%)')
ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=11, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_motion_bars.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

# ------------------------------------------------------------ joint case
diag = json.load(open(os.path.join(RES, 'joint_diagnosis.json')))
ret = pd.read_csv(os.path.join(RES, 'joint_retuned_test.csv'))
jr = RUNS[(RUNS.artifact == 'joint') & (RUNS.kernel == 'known')]
n = diag['n']
entries = [('Unprocessed', diag['counts']['raw'], 'None'),
           ('P1  per-artifact params', diag['counts']['P1 S,M,L'], 0),
           ('P2  per-artifact params', diag['counts']['P2 L,S,M'], 1),
           ('P1  re-tuned on joint dev', int(ret[ret.order == 'P1'].correct.sum()), 0),
           ('P2  re-tuned on joint dev', int(ret[ret.order == 'P2'].correct.sum()), 1)]
fig, ax = plt.subplots(figsize=(7.4, 4.2))
for i, (lab, c, col) in enumerate(entries):
    acc = 100 * c / n
    ax.barh(len(entries) - 1 - i, acc, height=0.6, color=COL[col], zorder=3)
    ax.text(acc + 1.5, len(entries) - 1 - i, f'{acc:.0f}%  ({c}/{n})', va='center', fontsize=13, color=INK)
ax.set_yticks(range(len(entries)), [e[0] for e in entries][::-1])
ax.set_xlim(0, 118); ax.set_xlabel('Exact decode accuracy (%)')
ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
plt.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_joint_bars.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

# step-by-step diagnosis
steps = [('Unprocessed', 'raw'), ('S only', 'S'), ('M only', 'M'), ('L only', 'L'),
         ('S → M', 'S->M'), ('M → S', 'M->S'), ('P1: S → M → L', 'P1 S,M,L'), ('P2: L → S → M', 'P2 L,S,M')]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, (lab, key) in enumerate(steps):
    c = diag['counts'][key]
    bad = key in ('S->M', 'M->S', 'P1 S,M,L', 'P2 L,S,M')
    ax.barh(len(steps) - 1 - i, 100 * c / n, height=0.6, color=COL['None'] if key == 'raw' else (COL[1] if bad else COL[0]), zorder=3)
    ax.text(100 * c / n + 1.5, len(steps) - 1 - i, f'{c}/{n}', va='center', fontsize=12, color=INK)
ax.set_yticks(range(len(steps)), [s[0] for s in steps][::-1])
ax.set_xlim(0, 100); ax.set_xlabel('Exact decode accuracy (%)')
ax.xaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
for s in ['top', 'right']:
    ax.spines[s].set_visible(False)
plt.tight_layout(); fig.savefig(os.path.join(FIG, 'fig_joint_steps.png'), dpi=160, bbox_inches='tight'); plt.close(fig)

# joint example: per-artifact chain over-sharpens; re-tuned chain reads it
ch = P['_joint_sets']['baseline']; fns = {**REGISTRY['spatial'], **REGISTRY['motion'], **REGISTRY['lowlight']}
RP = json.load(open(os.path.join(RES, 'joint_retuned_params.json')))
for sc, var in [('S08', 'j0'), ('S06', 'j1'), ('S10', 'j3')]:
    img, prm, msg = load(sc, 'joint', var)
    k = motion_kernel(prm['length'], prm['angle'])
    S = (fns[ch['spatial']], P['spatial'][ch['spatial']]); M = (fns[ch['motion']], dict(P['motion'][ch['motion']], psf=k))
    L = (fns[ch['lowlight']], P['lowlight'][ch['lowlight']])
    S2 = (laplacian_sharpen, dict(c=RP['c'], pre_sigma=1.0)); M2 = (wiener, dict(psf=k, K=RP['K'])); L2 = (clahe, dict(clip=RP['clip'], tiles=4))
    strip([('Input (all three)', img), ('P1, per-artifact params', pipeline('P1', S, M, L)(img)),
           ('P1, re-tuned', pipeline('P1', S2, M2, L2)(img))], sc, f'fig_joint_example_{sc}.png', msg, half=0.95)
# ------------------------------------------------------------ artifact model panels
from qr253.data import droplet_mask, illumination_mask


def model_panel(img, scene, model, model_title, fname, half=1.0, full=False, kernel=False):
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.0))
    view = img if full else crop(img, scene, half)
    axs[0].imshow(cv2.cvtColor(view, cv2.COLOR_BGR2RGB), interpolation='lanczos')
    axs[0].set_title('Degraded input', fontsize=14, color=INK)
    if kernel:
        axs[1].imshow(model, cmap='Blues', interpolation='nearest')
    else:
        axs[1].imshow(model, cmap='gray', vmin=0, vmax=1, interpolation='bilinear')
    axs[1].set_title(model_title, fontsize=14, color=INK)
    for ax in axs:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
    plt.tight_layout(); fig.savefig(os.path.join(FIG, fname), dpi=160, bbox_inches='tight'); plt.close(fig)


img, prm, msg = load('S10', 'spatial', 'finder_s3.5')
m = droplet_mask(img.shape, prm['center'], prm['axes'], prm['angle'])
m3 = (m * 255).astype(np.uint8)[..., None].repeat(3, 2)
model_panel(img, 'S10', crop(m3, 'S10', 1.0)[..., 0] / 255.0, 'Droplet mask (blur only inside)', 'fig_art_spatial.png')
img, prm, msg = load('S11', 'motion', 'L12_a45')
model_panel(img, 'S11', motion_kernel(prm['length'], prm['angle']),
            f"Line PSF  L = {prm['length']} px, θ ≈ {prm['angle']:.0f}°", 'fig_art_motion.png', kernel=True)
img, prm, msg = load('S08', 'lowlight', 'half_0.02')
seed = int(MAN[('S08', 'lowlight', 'half_0.02')]['seed'])
l = illumination_mask(img.shape, 'half', 0.02, np.random.default_rng(seed), SCENES['S08']['center'], SCENES['S08']['side'])
model_panel(img, 'S08', l, 'Illumination mask ℓ(u, v)', 'fig_art_lowlight.png', full=True)

print('figures:', sorted(os.listdir(FIG)))
