"""Create every degraded synthetic input (Eq. 1-2) and log its parameters + seed to a CSV."""
import sys, os, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, cv2
from qr253.data import spatial_blur, motion_blur, illumination_mask, low_light, sensor

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic')
SPATIAL = [(pos, sig) for pos in ['center', 'finder', 'edge', 'away'] for sig in [3.0, 3.5]]
MOTION = [(L, ang) for L in [9, 12] for ang in [0, 45, 90]]
LOWLIGHT = [('global', 0.030), ('global', 0.022), ('gradient', 0.030), ('gradient', 0.022),
            ('shadow', 0.022), ('shadow', 0.016), ('half', 0.030), ('half', 0.020)]
N_JOINT = 6
JOINT_SIGMA, JOINT_L, JOINT_LEVEL = float(os.environ.get('JS', 2.0)), float(os.environ.get('JL', 6)), float(os.environ.get('JV', 0.06))


def droplet_geometry(g, pos, rng):
    side = g['side']
    if pos == 'center':
        c, a = g['center'], 0.32
    elif pos == 'finder':
        c, a = g['finders'][rng.integers(3)], 0.32
    elif pos == 'edge':
        t = rng.uniform(0, 2 * np.pi)
        c, a = [g['center'][0] + 0.45 * side * np.cos(t), g['center'][1] + 0.45 * side * np.sin(t)], 0.45
    else:   # 'away': droplet somewhere that does not touch the QR card
        t = rng.uniform(0, 2 * np.pi)
        c, a = [g['center'][0] + 1.25 * side * np.cos(t), g['center'][1] + 1.25 * side * np.sin(t)], 0.32
    return [float(c[0]), float(c[1])], (a * side, 0.8 * a * side), float(rng.uniform(0, 180))


def main():
    scenes = json.load(open(os.path.join(ROOT, 'scenes.json')))
    rows = []
    for art in ['spatial', 'motion', 'lowlight', 'joint']:
        os.makedirs(os.path.join(ROOT, art), exist_ok=True)
    for si, s in enumerate(scenes):
        x = cv2.imread(os.path.join(ROOT, 'clean', s['scene'] + '.png')).astype(np.float32) / 255
        base = dict(scene=s['scene'], split=s['split'], message=s['message'])

        def save(art, vid, y, seed, **params):
            name = f"{s['scene']}_{art}_{vid}.png"
            cv2.imwrite(os.path.join(ROOT, art, name), sensor(y, np.random.default_rng(seed)))
            rows.append(dict(base, artifact=art, variant=vid, file=f'{art}/{name}', seed=seed,
                             params=json.dumps(params)))

        for vi, (pos, sig) in enumerate(SPATIAL):
            seed = 1000 * si + vi
            c, axes, ang = droplet_geometry(s, pos, np.random.default_rng(seed))
            y, _ = spatial_blur(x, c, axes, ang, sig)
            save('spatial', f'{pos}_s{sig}', y, seed, pos=pos, sigma=sig, center=c, axes=axes, angle=ang)
        for vi, (L, ang) in enumerate(MOTION):
            seed = 1000 * si + 100 + vi
            a = ang + float(np.random.default_rng(seed).uniform(-8, 8))
            y, k = motion_blur(x, L, a)
            save('motion', f'L{L}_a{ang}', y, seed, length=L, angle=a)
        for vi, (mode, lev) in enumerate(LOWLIGHT):
            seed = 1000 * si + 200 + vi
            l = illumination_mask(x.shape, mode, lev, np.random.default_rng(seed), s['center'], s['side'])
            save('lowlight', f'{mode}_{lev}', low_light(x, l), seed, mode=mode, level=lev)
        for vi in range(N_JOINT):     # y_J = S(x . l) * k   (all three artifacts)
            seed = 1000 * si + 300 + vi
            r = np.random.default_rng(seed)
            mode = ['global', 'gradient', 'shadow'][vi % 3]
            pos = ['center', 'finder', 'edge'][r.integers(3)]
            ang = float([0, 45, 90][r.integers(3)] + r.uniform(-8, 8))
            l = illumination_mask(x.shape, mode, JOINT_LEVEL, r, s['center'], s['side'])
            c, axes, dang = droplet_geometry(s, pos, r)
            y = low_light(x, l)
            light = float(l[int(np.clip(c[1], 0, l.shape[0] - 1)), int(np.clip(c[0], 0, l.shape[1] - 1))])
            y, _ = spatial_blur(y, c, axes, dang, JOINT_SIGMA, light=light)
            y, k = motion_blur(y, JOINT_L, ang)
            save('joint', f'j{vi}', y, seed, mode=mode, level=JOINT_LEVEL, pos=pos, sigma=JOINT_SIGMA,
                 center=c, axes=axes, drop_angle=dang, length=JOINT_L, angle=ang)
    with open(os.path.join(ROOT, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(len(rows), 'degraded images written')


if __name__ == '__main__':
    main()
