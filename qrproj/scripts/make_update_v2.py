"""Corrected numbers + figures for the project-update slides (v2).

Same midterm experiment (synthetic test split, parameters frozen in results/params.json and
results/joint_retuned_params.json), but every number is the jittered decode rate (8 decodes per
output, qr253/jitter.py) with a 95 % bootstrap interval over the 8 test scenes, plus paired
differences ours - baseline. Also re-runs the joint 'which step breaks it' diagnosis with jittering.

Needs results/jitter_test_runs.csv (scripts/evaluate_jitter_synthetic.py).
Writes results/update_v2/{numbers.json, paired.csv, joint_diagnosis.csv} and figures/v2_*.png
"""
import sys, os, csv, json
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qr253.methods import laplacian_sharpen, wiener, clahe, identity
from qr253.data import motion_kernel
from qr253.jitter import versions

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RES, FIG = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'figures')
DATA = os.path.join(ROOT, 'data', 'synthetic')
OUT = os.path.join(RES, 'update_v2')
P = json.load(open(os.path.join(RES, 'params.json')))

INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
COL = ['#a8a69f', '#2a78d6', '#eb6834', '#1baf7a']          # unprocessed, baseline 1, baseline 2, ours
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 13, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'figure.facecolor': '#FBFBF8', 'axes.facecolor': '#FBFBF8', 'savefig.facecolor': '#FBFBF8'})


# ----------------------------------------------------------------------------- statistics
def load_runs():
    rows = list(csv.DictReader(open(os.path.join(RES, 'jitter_test_runs.csv'))))
    for r in rows:
        r['jit_acc'] = float(r['jit_acc']); r['single'] = int(r['single'])
    return rows


def boot(per_scene, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    k = list(per_scene)
    s = np.array([np.sum(per_scene[x]) for x in k]); c = np.array([len(per_scene[x]) for x in k])
    idx = rng.integers(0, len(k), (n_boot, len(k)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stat(rows, art, kernel, method, variant_prefix=None):
    g = [r for r in rows if r['artifact'] == art and r['kernel'] == kernel and r['method'] == method
         and (variant_prefix is None or r['variant'].startswith(variant_prefix))]
    per = {}
    for r in g:
        per.setdefault(r['scene'], []).append(r['jit_acc'])
    lo, hi = boot(per)
    return dict(n=len(g), single=sum(r['single'] for r in g), acc=100 * np.mean([r['jit_acc'] for r in g]),
                lo=100 * lo, hi=100 * hi)


def paired(rows, art, kernel, a, b):
    va = {(r['scene'], r['variant']): r['jit_acc'] for r in rows if (r['artifact'], r['kernel'], r['method']) == (art, kernel, a)}
    vb = {(r['scene'], r['variant']): r['jit_acc'] for r in rows if (r['artifact'], r['kernel'], r['method']) == (art, kernel, b)}
    per = {}
    for k in va:
        per.setdefault(k[0], []).append(va[k] - vb[k])
    lo, hi = boot(per)
    d = np.mean([x for v in per.values() for x in v])
    return dict(artifact=art, kernel=kernel, comparison=f'{a} - {b}', diff=round(100 * d, 1),
                lo=round(100 * lo, 1), hi=round(100 * hi, 1), significant=int(lo > 0 or hi < 0))


# ----------------------------------------------------------------------------- joint diagnosis
STEPS = ['Unprocessed', 'S only', 'M only', 'L only', 'S → M', 'M → S', 'P1: S → M → L', 'P2: L → S → M']


def diag_job(r):
    p = json.loads(r['params'])
    img = cv2.imread(os.path.join(DATA, r['file']))
    k = motion_kernel(p['length'], p['angle'])
    S = lambda im: laplacian_sharpen(im, **P['spatial']['Laplacian'])
    M = lambda im: wiener(im, psf=k, **P['motion']['Wiener'])
    L = lambda im: clahe(im, **P['lowlight']['CLAHE'])
    chains = {'Unprocessed': [], 'S only': [S], 'M only': [M], 'L only': [L], 'S → M': [S, M], 'M → S': [M, S],
              'P1: S → M → L': [S, M, L], 'P2: L → S → M': [L, S, M]}
    det = cv2.QRCodeDetector()
    out = []
    for name, fns in chains.items():
        im = img
        for f in fns:
            im = f(im)
        ok = [(det.detectAndDecode(v)[0] or '') == r['message'] for _, v, _ in versions(im)]
        out.append(dict(scene=r['scene'], variant=r['variant'], chain=name, single=int(ok[0]), jit=sum(ok) / len(ok)))
    return out


def joint_diagnosis():
    man = [r for r in csv.DictReader(open(os.path.join(DATA, 'manifest.csv')))
           if r['artifact'] == 'joint' and r['split'] == 'test']
    with Pool(6) as pool:
        rows = [x for o in pool.map(diag_job, man) for x in o]
    res = {}
    for c in STEPS:
        g = [r for r in rows if r['chain'] == c]
        per = {}
        for r in g:
            per.setdefault(r['scene'], []).append(r['jit'])
        lo, hi = boot(per)
        res[c] = dict(n=len(g), single=sum(r['single'] for r in g), acc=100 * np.mean([r['jit'] for r in g]),
                      lo=100 * lo, hi=100 * hi)
    return res


# ----------------------------------------------------------------------------- figures
def bars(ax, labels, stats, colors, ylabel=True):
    x = np.arange(len(labels))
    acc = [s['acc'] for s in stats]
    err = np.array([[s['acc'] - s['lo'] for s in stats], [s['hi'] - s['acc'] for s in stats]])
    ax.bar(x, acc, 0.62, color=colors, zorder=2)
    ax.errorbar(x, acc, yerr=err, fmt='none', ecolor=INK, elinewidth=1.4, capsize=5, zorder=3)
    for xi, s in zip(x, stats):
        ax.text(xi, s['hi'] + 3, f'{s["acc"]:.0f}%', ha='center', va='bottom', fontsize=15, fontweight='bold', color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
    if ylabel:
        ax.set_ylabel('Decode accuracy, avg of 8 re-scans (%)', fontsize=12)
    ax.grid(axis='y', color=GRID, zorder=0)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def single_fig(fname, labels, stats, note):
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    bars(ax, labels, stats, COL)
    ax.text(0.0, -0.2, note, transform=ax.transAxes, fontsize=11, color=INK2, va='top')
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=170, bbox_inches='tight'); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = load_runs()
    N = {}
    sp = ['None', 'USM', 'Laplacian', 'Local USM (ours)']
    mo = ['None', 'Wiener', 'RL', 'Smoothed RL (ours)']
    ll = ['None', 'Gamma', 'CLAHE', 'CLAHE blend (ours)']
    jt = ['None', 'P1 baseline', 'P2 baseline', 'P1 modified', 'P2 modified', 'P1 re-tuned', 'P2 re-tuned']
    N['spatial'] = {m: stat(rows, 'spatial', 'known', m) for m in sp}
    N['spatial_finder'] = {m: stat(rows, 'spatial', 'known', m, 'finder') for m in sp}
    N['motion_known'] = {m: stat(rows, 'motion', 'known', m) for m in mo}
    N['motion_mismatch'] = {m: stat(rows, 'motion', 'mismatch', m) for m in mo}
    N['lowlight'] = {m: stat(rows, 'lowlight', 'known', m) for m in ll}
    for mode in ('global', 'half'):
        N[f'lowlight_{mode}'] = {m: stat(rows, 'lowlight', 'known', m, mode) for m in ll}
    N['joint_known'] = {m: stat(rows, 'joint', 'known', m) for m in jt}
    N['joint_mismatch'] = {m: stat(rows, 'joint', 'mismatch', m) for m in jt}
    pairs = [paired(rows, 'spatial', 'known', 'Local USM (ours)', b) for b in ('USM', 'Laplacian')]
    pairs += [paired(rows, 'motion', k, 'Smoothed RL (ours)', b) for k in ('known', 'mismatch') for b in ('RL', 'Wiener')]
    pairs += [paired(rows, 'lowlight', 'known', 'CLAHE blend (ours)', b) for b in ('CLAHE', 'Gamma')]
    pairs += [paired(rows, 'joint', k, 'P1 re-tuned', 'P2 re-tuned') for k in ('known', 'mismatch')]
    pairs += [paired(rows, 'joint', 'known', f'{o} modified', f'{o} baseline') for o in ('P1', 'P2')]
    with open(os.path.join(OUT, 'paired.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0])); w.writeheader(); w.writerows(pairs)
    N['joint_diagnosis'] = joint_diagnosis()
    json.dump(N, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1)

    # --- figures
    note = 'Error bars: 95% CI, bootstrap over the 8 test scenes.'
    single_fig('v2_spatial_bars.png', ['Unprocessed', 'USM', 'Laplacian', 'Local USM\n(ours)'],
               [N['spatial'][m] for m in sp], note)
    single_fig('v2_lowlight_bars.png', ['Unprocessed', 'Gamma', 'CLAHE', 'CLAHE blend\n(ours)'],
               [N['lowlight'][m] for m in ll], note)

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.9), sharey=True)
    lab = ['Unproc.', 'Wiener', 'RL', 'Smoothed\nRL (ours)']
    bars(axs[0], lab, [N['motion_known'][m] for m in mo], COL)
    bars(axs[1], lab, [N['motion_mismatch'][m] for m in mo], COL, ylabel=False)
    axs[0].set_title('True PSF', fontsize=14, color=INK)
    axs[1].set_title('PSF off by +20% length, +10°', fontsize=14, color=INK)
    axs[0].text(0.0, -0.2, note, transform=axs[0].transAxes, fontsize=11, color=INK2, va='top')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'v2_motion_bars.png'), dpi=170, bbox_inches='tight'); plt.close(fig)

    # joint: left = diagnosis, right = chained pipelines
    D = N['joint_diagnosis']
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    y = np.arange(len(STEPS))[::-1]
    acc = [D[s]['acc'] for s in STEPS]
    err = np.array([[D[s]['acc'] - D[s]['lo'] for s in STEPS], [D[s]['hi'] - D[s]['acc'] for s in STEPS]])
    cols = [COL[0]] + [COL[1]] * 3 + [COL[2]] * 4
    ax.barh(y, acc, 0.66, color=cols, zorder=2)
    ax.errorbar(acc, y, xerr=err, fmt='none', ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
    for yi, s in zip(y, STEPS):
        ax.text(D[s]['hi'] + 2, yi, f'{D[s]["acc"]:.0f}%', va='center', fontsize=12, color=INK)
    ax.set_yticks(y, STEPS); ax.set_xlim(0, 105)
    ax.set_xlabel('Decode accuracy, avg of 8 re-scans (%)', fontsize=12)
    ax.grid(axis='x', color=GRID, zorder=0)
    for sp_ in ('top', 'right'):
        ax.spines[sp_].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'v2_joint_steps.png'), dpi=170, bbox_inches='tight'); plt.close(fig)

    J = N['joint_known']
    order = ['None', 'P1 baseline', 'P2 baseline', 'P1 modified', 'P2 modified', 'P1 re-tuned', 'P2 re-tuned']
    names = ['Unprocessed', 'P1 baselines, per-artifact params', 'P2 baselines, per-artifact params',
             'P1 ours, per-artifact params', 'P2 ours, per-artifact params',
             'P1 baselines, re-tuned on joint dev', 'P2 baselines, re-tuned on joint dev']
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    y = np.arange(len(order))[::-1]
    acc = [J[m]['acc'] for m in order]
    err = np.array([[J[m]['acc'] - J[m]['lo'] for m in order], [J[m]['hi'] - J[m]['acc'] for m in order]])
    cols = [COL[0], COL[1], COL[1], COL[3], COL[3], COL[2], COL[2]]
    ax.barh(y, acc, 0.66, color=cols, zorder=2)
    ax.errorbar(acc, y, xerr=err, fmt='none', ecolor=INK, elinewidth=1.2, capsize=4, zorder=3)
    for yi, m in zip(y, order):
        ax.text(J[m]['hi'] + 2, yi, f'{J[m]["acc"]:.0f}%', va='center', fontsize=12, color=INK)
    ax.set_yticks(y, names, fontsize=11); ax.set_xlim(0, 105)
    ax.set_xlabel('Decode accuracy, avg of 8 re-scans (%)', fontsize=12)
    ax.grid(axis='x', color=GRID, zorder=0)
    for sp_ in ('top', 'right'):
        ax.spines[sp_].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'v2_joint_bars.png'), dpi=170, bbox_inches='tight'); plt.close(fig)

    # --- print
    for k, v in N.items():
        print(k)
        for m, s in v.items():
            print(f'   {m:22s} {s["acc"]:5.1f} [{s["lo"]:5.1f}, {s["hi"]:5.1f}]  single {s["single"]}/{s["n"]}')
    for p in pairs:
        print(f'{p["artifact"]:9s} {p["kernel"]:9s} {p["comparison"]:40s} {p["diff"]:+5.1f} [{p["lo"]:+5.1f}, {p["hi"]:+5.1f}] {"*" if p["significant"] else ""}')


if __name__ == '__main__':
    main()
