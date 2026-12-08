"""Mixed-severity synthetic set: clean + mild + moderate + severe images, one parameter set per method.

Why: a phone does not know how degraded a photo is, so one fixed setting has to handle clean,
mildly and badly degraded photos. A fixed-strength baseline must trade one against the other;
an adaptive method (our modifications) should be able to do both. The original set had only
one severity band and no clean images, so this trade-off was never tested.

Per scene (same 12 BSDS500 scenes, same 4 dev / 8 test split as data/synthetic):
  spatial : 3 clean copies + {mild, moderate, severe} x {centre, finder, edge} droplet   = 12
  motion  :                  {mild, moderate, severe} x {0, 45, 90 deg (+-8)}           =  9
  lowlight: 3 clean copies + {mild, moderate, severe} x {global, gradient, shadow, half} = 15
Clean copies differ only in sensor-noise / JPEG seed. Motion has no clean images because what a
deconvolution does to a sharp photo depends on a PSF estimator we do not have yet.

Writes data/synthetic_mixed/<artifact>/*.png and data/synthetic_mixed/manifest.csv.
"""
import sys, os, json, csv
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from qr253.data import spatial_blur, motion_blur, illumination_mask, low_light, sensor
from make_degraded import droplet_geometry

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'data', 'synthetic')
OUT = os.path.join(HERE, '..', 'data', 'synthetic_mixed')

LEVELS = {                                   # severity -> artifact strength
    'spatial': {'mild': 2.0, 'moderate': 3.5, 'severe': 5.0},          # droplet blur sigma (px)
    'motion': {'mild': 5, 'moderate': 9, 'severe': 14},                # PSF length (px); module = 5 px
    'lowlight': {'mild': 0.10, 'moderate': 0.03, 'severe': 0.018},     # light level at the QR code
}
N_CLEAN = 3


def main():
    scenes = json.load(open(os.path.join(SRC, 'scenes.json')))
    rows = []
    for art in LEVELS:
        os.makedirs(os.path.join(OUT, art), exist_ok=True)
    for si, s in enumerate(scenes):
        x = cv2.imread(os.path.join(SRC, 'clean', s['scene'] + '.png')).astype(np.float32) / 255
        base = dict(scene=s['scene'], split=s['split'], message=s['message'])

        def save(art, vid, level, y, seed, **params):
            name = f"{s['scene']}_{art}_{vid}.png"
            cv2.imwrite(os.path.join(OUT, art, name), sensor(y, np.random.default_rng(seed)))
            rows.append(dict(base, artifact=art, variant=vid, level=level, file=f'{art}/{name}',
                             seed=seed, params=json.dumps(params)))

        for art in ('spatial', 'lowlight'):
            for c in range(N_CLEAN):
                save(art, f'clean_c{c}', 'clean', x, 50000 + 1000 * si + 10 * c + (art == 'lowlight'))
        for li, (lvl, sig) in enumerate(LEVELS['spatial'].items()):
            for pi, pos in enumerate(['center', 'finder', 'edge']):
                seed = 60000 + 1000 * si + 10 * li + pi
                c, axes, ang = droplet_geometry(s, pos, np.random.default_rng(seed))
                y, _ = spatial_blur(x, c, axes, ang, sig)
                save('spatial', f'{lvl}_{pos}', lvl, y, seed, pos=pos, sigma=sig, center=c, axes=axes, angle=ang)
        for li, (lvl, L) in enumerate(LEVELS['motion'].items()):
            for ai, ang in enumerate([0, 45, 90]):
                seed = 70000 + 1000 * si + 10 * li + ai
                a = ang + float(np.random.default_rng(seed).uniform(-8, 8))
                y, _ = motion_blur(x, L, a)
                save('motion', f'{lvl}_a{ang}', lvl, y, seed, length=L, angle=a)
        for li, (lvl, lev) in enumerate(LEVELS['lowlight'].items()):
            for mi, mode in enumerate(['global', 'gradient', 'shadow', 'half']):
                seed = 80000 + 1000 * si + 10 * li + mi
                l = illumination_mask(x.shape, mode, lev, np.random.default_rng(seed), s['center'], s['side'])
                save('lowlight', f'{lvl}_{mode}', lvl, low_light(x, l), seed, mode=mode, light=lev)

    with open(os.path.join(OUT, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    from collections import Counter
    c = Counter((r['artifact'], r['split']) for r in rows)
    print(len(rows), 'images:', dict(sorted(c.items())))


if __name__ == '__main__':
    main()
