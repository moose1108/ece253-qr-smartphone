"""Stress tests: synthetic conditions built around the weakness each modification targets.

  spatial  (Local USM)    : 3 droplets of different size/strength per image, some on the code and
                            some elsewhere, plus low or medium sensor noise. A single global USM
                            strength must sharpen the worst droplet without blowing up noise in
                            the sharp regions.
  motion   (Smoothed RL)  : the same blur (length 9 or 14 px) at three sensor-noise levels.
                            Plain RL amplifies noise into ringing as noise grows; smoothing
                            between iterations should help most at high noise.
  lowlight (CLAHE blend)  : light falls ON the code while the rest of the frame is dark
                            ('qr_lit'), or a bright/dark split across the code ('half_bright'),
                            plus normally lit noisy frames ('normal'). Global CLAHE treats lit and
                            dark tiles alike; the blend should leave lit modules alone.

`level` holds the sub-condition used in the per-level report. Same 12 scenes, same dev/test split.
Writes data/synthetic_stress/<artifact>/*.png and manifest.csv.
"""
import sys, os, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, cv2
from scipy.ndimage import gaussian_filter
from qr253.data import spatial_blur, motion_blur, illumination_mask, low_light, sensor

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'data', 'synthetic')
OUT = os.path.join(HERE, '..', 'data', 'synthetic_stress')

NOISE = {'noise_low': dict(read_sigma=0.006, shot=0.0006),     # what every earlier image used
         'noise_mid': dict(read_sigma=0.015, shot=0.003),
         'noise_high': dict(read_sigma=0.03, shot=0.008)}


def multi_droplet(x, s, rng):
    """Three droplets: one on the code (random strength), one near it, one away from it."""
    side, (cx, cy) = s['side'], s['center']
    y, info = x, []
    for dist in (rng.uniform(0, 0.3), rng.uniform(0.4, 0.7), rng.uniform(1.0, 1.5)):
        t = rng.uniform(0, 2 * np.pi)
        c = [cx + dist * side * np.cos(t), cy + dist * side * np.sin(t)]
        a = rng.uniform(0.18, 0.35) * side
        sig = float(rng.choice([2.0, 3.5, 5.0]))
        y, _ = spatial_blur(y, c, (a, 0.8 * a), float(rng.uniform(0, 180)), sig)
        info.append(dict(center=[float(c[0]), float(c[1])], axis=float(a), sigma=sig))
    return y, info


def lit_mask(shape, s, mode, dark, rng):
    H, W = shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = s['center']; side = s['side']
    if mode == 'qr_lit':           # a lamp spot centred on the code, rest of the frame dark
        r = 0.8 * side
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
        return (dark + (0.75 - dark) * spot).astype(np.float32)
    if mode == 'half_bright':      # bright/dark split crossing the code
        t = rng.uniform(0, 2 * np.pi)
        proj = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / side
        step = 1 / (1 + np.exp(-proj / 0.04))
        return (dark + (0.95 - dark) * step).astype(np.float32)
    raise ValueError(mode)


def main():
    scenes = json.load(open(os.path.join(SRC, 'scenes.json')))
    rows = []
    for art in ('spatial', 'motion', 'lowlight'):
        os.makedirs(os.path.join(OUT, art), exist_ok=True)
    for si, s in enumerate(scenes):
        x = cv2.imread(os.path.join(SRC, 'clean', s['scene'] + '.png')).astype(np.float32) / 255
        base = dict(scene=s['scene'], split=s['split'], message=s['message'])

        def save(art, vid, level, y, seed, noise, **params):
            name = f"{s['scene']}_{art}_{vid}.png"
            cv2.imwrite(os.path.join(OUT, art, name), sensor(y, np.random.default_rng(seed), **NOISE[noise]))
            rows.append(dict(base, artifact=art, variant=vid, level=level, file=f'{art}/{name}', seed=seed,
                             params=json.dumps(dict(params, noise=noise))))

        for ni, noise in enumerate(['noise_low', 'noise_mid']):
            for k in range(4):
                seed = 90000 + 1000 * si + 10 * ni + k
                y, info = multi_droplet(x, s, np.random.default_rng(seed))
                save('spatial', f'{noise}_d{k}', noise, y, seed, noise, droplets=info)
        for ni, noise in enumerate(NOISE):
            for L in (9, 14):
                for ai, ang in enumerate([0, 45, 90]):
                    seed = 100000 + 1000 * si + 100 * ni + 10 * (L == 14) + ai
                    a = ang + float(np.random.default_rng(seed).uniform(-8, 8))
                    y, _ = motion_blur(x, L, a)
                    save('motion', f'{noise}_L{L}_a{ang}', noise, y, seed, noise, length=L, angle=a)
        for k in range(2):
            seed = 110000 + 1000 * si + k
            save('lowlight', f'normal_{k}', 'normal', low_light(x, np.full(x.shape[:2], 0.8, np.float32)),
                 seed, 'noise_mid', mode='normal', light=0.8)
        for mi, mode in enumerate(['qr_lit', 'half_bright']):
            for di, dark in enumerate([0.05, 0.02]):
                for k in range(2):
                    seed = 120000 + 1000 * si + 100 * mi + 10 * di + k
                    l = lit_mask(x.shape, s, mode, dark, np.random.default_rng(seed))
                    save('lowlight', f'{mode}_d{dark}_{k}', mode, low_light(x, l), seed, 'noise_mid',
                         mode=mode, dark=dark)

    with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(len(rows), 'images:', dict(sorted(Counter((r['artifact'], r['split']) for r in rows).items())))


if __name__ == '__main__':
    main()
