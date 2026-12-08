"""Before/after crops on BoofCV photos: every method, the same QR code, with its decode result.

Usage: python scripts/show_boofcv_examples.py category/image.jpg[:qr_index] ...
Writes figures/boofcv_examples/<category>_<image>_qr<k>.png
"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np, cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate_boofcv import parse_truth, build_methods, detect_all, match, DATA, RES, ROOT

OUT = os.path.join(ROOT, 'figures', 'boofcv_examples')


def crop_box(quad, shape, margin=0.6):
    x0, y0 = quad.min(0); x1, y1 = quad.max(0)
    w, h = x1 - x0, y1 - y0
    x0, x1 = int(max(0, x0 - margin * w)), int(min(shape[1], x1 + margin * w))
    y0, y1 = int(max(0, y0 - margin * h)), int(min(shape[0], y1 + margin * h))
    return x0, y0, x1, y1


def show(spec, params):
    path, _, k = spec.partition(':')
    k = int(k or 0)
    cat, name = path.split('/')
    img = cv2.imread(os.path.join(DATA, cat, name))
    truths = parse_truth(os.path.join(DATA, cat, name.rsplit('.', 1)[0] + '.txt'))
    x0, y0, x1, y1 = crop_box(truths[k], img.shape)
    methods = build_methods(params, None)
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods), 3.2))
    for ax, (mname, fn, kw) in zip(axes, methods):
        out = fn(img, **kw)
        rows, _ = match(truths, detect_all(out))
        det, text = rows[k]
        status = 'decoded' if text else ('found, not read' if det else 'not detected')
        color = 'green' if text else 'red'
        ax.imshow(cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        ax.set_title(f'{mname}\n{status}', fontsize=9, color=color)
        ax.axis('off')
    fig.suptitle(f'BoofCV {cat}/{name}, QR #{k}  ({img.shape[1]}x{img.shape[0]} px, crop shown)', fontsize=10)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f'{cat}_{name.rsplit(".", 1)[0]}_qr{k}.png')
    fig.savefig(f, dpi=110); plt.close(fig)
    print(f)


if __name__ == '__main__':
    params = json.load(open(os.path.join(RES, 'params.json')))
    for s in sys.argv[1:]:
        show(s, params)
