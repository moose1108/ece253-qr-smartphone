"""Build the 12 clean synthetic QR scenes (4 dev + 8 test) on BSDS500 backgrounds."""
import sys, os, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, cv2
from qr253.data import make_scene
from qr253.evaluate import decode

BSDS = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/dl/BSDS500/BSDS500/data/images/test'
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'synthetic', 'clean')
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(253)
files = sorted(glob.glob(os.path.join(BSDS, '*.jpg')))
picked = [files[i] for i in rng.choice(len(files), 40, replace=False)]
scenes = []
EXCLUDE = {'198087.jpg', '15062.jpg'}   # people photos: not used for slides
for f in picked:
    if os.path.basename(f) in EXCLUDE:
        continue
    img = cv2.imread(f)
    if img.shape[0] > img.shape[1]:          # keep landscape orientation like a phone photo
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    sid = len(scenes) + 1
    msg = f'ECE253 synthetic QR {sid:02d}'      # same payload length for every scene
    x, geom = make_scene(img, msg, rng)
    u8 = np.clip(x * 255 + 0.5, 0, 255).astype(np.uint8)
    det, text = decode(u8)
    if text != msg:      # acceptance check: clean scene must decode
        print('rejecting', f); continue
    name = f'S{sid:02d}'
    cv2.imwrite(os.path.join(OUT, name + '.png'), u8)
    scenes.append(dict(scene=name, split='dev' if sid <= 4 else 'test', message=msg,
                       bsds_file=os.path.basename(f), **geom))
    if len(scenes) == 12:
        break
json.dump(scenes, open(os.path.join(OUT, '..', 'scenes.json'), 'w'), indent=1)
print(len(scenes), 'scenes; dev =', [s['scene'] for s in scenes if s['split'] == 'dev'])
