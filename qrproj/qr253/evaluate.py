"""Shared evaluation: one fixed OpenCV QRCodeDetector for every experiment (Section 5.5)."""
import time
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

_DETECTOR = cv2.QRCodeDetector()   # default settings, never changed


def decode(img_u8):
    """Return (detected, decoded_text). The full image is passed, never a crop."""
    ok, pts = _DETECTOR.detect(img_u8)
    text, _, _ = _DETECTOR.detectAndDecode(img_u8)
    return bool(ok and pts is not None), (text or '')


def outcome(detected, text, truth):
    if text == truth:
        return 'correct'
    if text:
        return 'wrong_message'
    return 'detected_not_decoded' if detected else 'not_detected'


def luma(img_u8):
    return cv2.cvtColor(img_u8, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float32) / 255.0


def quality(img_u8, clean_u8):
    a, b = luma(img_u8), luma(clean_u8)
    return (peak_signal_noise_ratio(b, a, data_range=1.0),
            structural_similarity(b, a, data_range=1.0))


def run_one(fn, params, img_u8, truth, clean_u8=None):
    t0 = time.perf_counter()
    out = fn(img_u8, **params)
    dt = time.perf_counter() - t0
    det, text = decode(out)
    row = dict(detected=det, decoded=text, correct=(text == truth),
               outcome=outcome(det, text, truth), time_ms=1000 * dt)
    if clean_u8 is not None:
        row['psnr'], row['ssim'] = quality(out, clean_u8)
    return row, out
