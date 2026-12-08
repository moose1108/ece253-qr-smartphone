"""Jittered decoding: decode an image plus 7 imperceptibly changed copies and average the outcome.

The OpenCV QR decoder is unstable near its limit: a 2 % rescale or a JPEG re-save can flip a
result (see scripts/noise_floor.py). Averaging over these copies gives a decode *rate* per image
in [0, 1] instead of a single 0/1 outcome, which lowers the variance of method comparisons.

The perturbations are applied to the image that is handed to the decoder, i.e. AFTER any
restoration method, so they measure decoder instability, not a change to the method's input.
"""
import numpy as np
import cv2


def _resize(s):
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return lambda im: cv2.resize(im, None, fx=s, fy=s, interpolation=interp)


def _jpeg(im, q=95):
    return cv2.imdecode(cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


# name -> (function, how label coordinates move: ('scale', s) or ('shift', -1))
PERTURB = {
    'scale_0.95': (_resize(0.95), ('scale', 0.95)),
    'scale_0.98': (_resize(0.98), ('scale', 0.98)),
    'scale_1.02': (_resize(1.02), ('scale', 1.02)),
    'scale_1.05': (_resize(1.05), ('scale', 1.05)),
    'shift_1px': (lambda im: np.ascontiguousarray(im[1:, 1:]), ('shift', -1.0)),
    'jpeg_q95': (_jpeg, ('scale', 1.0)),
    'bright_1.02': (lambda im: np.clip(im.astype(np.float32) * 1.02, 0, 255).astype(np.uint8), ('scale', 1.0)),
}
N_VERSIONS = 1 + len(PERTURB)


def versions(img):
    """Yield (name, image, label_fn): the original first, then every perturbed copy.
    label_fn maps label corner coordinates (N x 2 array) into the copy's coordinates."""
    yield 'original', img, (lambda q: q)
    for name, (fn, (kind, v)) in PERTURB.items():
        lf = (lambda q, v=v: q * v) if kind == 'scale' else (lambda q, v=v: q + v)
        yield name, fn(img), lf
