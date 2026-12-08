"""Synthetic QR scene generation and artifact simulation (Section 4.1 of the proposal).

All images are float32 BGR in [0, 1] unless stated otherwise.
    y_S = S(x)                 localized (droplet) blur
    y_M = x * k_{L,theta}      line-shaped motion blur
    y_L = x . l(u, v)          illumination mask (+ sensor noise)
    y_J = S(x . l) * k         all three
Every degraded image additionally gets mild sensor noise and JPEG compression,
because a phone never hands the decoder a noise-free image.
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

QR_VERSION = 2
QR_BORDER = 4            # quiet zone in modules
MODULE_PX = 5            # apparent module size in pixels
N_MOD = 17 + 4 * QR_VERSION + 2 * QR_BORDER   # 33 modules incl. quiet zone


# --------------------------------------------------------------------------- QR
def qr_matrix(msg):
    import qrcode      # only needed to generate scenes; evaluation scripts can skip it
    q = qrcode.QRCode(version=QR_VERSION, error_correction=qrcode.constants.ERROR_CORRECT_M,
                      box_size=1, border=QR_BORDER)
    q.add_data(msg)
    q.make(fit=False)
    return np.array(q.get_matrix(), dtype=np.uint8)   # 1 = black module


def make_scene(bg_bgr_u8, msg, rng):
    """Paste a printed QR card (slightly rotated) onto a BSDS500 background.

    Returns clean scene x (float BGR) and geometry dict with QR centre,
    finder-pattern centres and QR side length in scene pixels."""
    bg = bg_bgr_u8.astype(np.float32) / 255.0
    H, W = bg.shape[:2]
    m = qr_matrix(msg)
    paper_white, ink_black = 0.93, 0.07
    card = np.where(m == 1, ink_black, paper_white).astype(np.float32)
    card = cv2.resize(card, None, fx=MODULE_PX, fy=MODULE_PX, interpolation=cv2.INTER_NEAREST)
    side = card.shape[0]
    angle = rng.uniform(-10, 10)
    diag = side * 1.45
    cx = rng.uniform(diag / 2 + 5, W - diag / 2 - 5)
    cy = rng.uniform(diag / 2 + 5, H - diag / 2 - 5)
    M = cv2.getRotationMatrix2D((side / 2, side / 2), angle, 1.0)
    M[:, 2] += (cx - side / 2, cy - side / 2)
    warped = cv2.warpAffine(card, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    alpha = cv2.warpAffine(np.ones_like(card), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    # slight warm paper tint so the card is not pure grey
    tint = np.array([0.96, 0.99, 1.0], np.float32)
    x = bg * (1 - alpha[..., None]) + (warped[..., None] * tint) * alpha[..., None]

    def to_scene(u, v):   # module coordinates -> scene pixels
        p = np.array([u * MODULE_PX, v * MODULE_PX, 1.0])
        return (M @ p).tolist()
    b = QR_BORDER
    n = N_MOD - 2 * QR_BORDER
    geom = dict(center=to_scene(N_MOD / 2, N_MOD / 2),
                finders=[to_scene(b + 3.5, b + 3.5), to_scene(b + n - 3.5, b + 3.5),
                         to_scene(b + 3.5, b + n - 3.5)],
                side=float(side), angle=float(angle))
    return np.clip(x, 0, 1).astype(np.float32), geom


# ------------------------------------------------------------------- artifacts
def droplet_mask(shape, center, axes, angle):
    H, W = shape[:2]
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (int(round(center[0])), int(round(center[1]))),
                (int(axes[0]), int(axes[1])), angle, 0, 360, 1.0, -1)
    return np.clip(gaussian_filter(m, 0.25 * min(axes)), 0, 1)


def spatial_blur(x, center, axes, angle, sigma, haze=0.10, light=1.0):
    """S(.): blur only inside a smooth elliptical 'droplet' region, with mild haze.
    `light` is the scene brightness that the droplet scatters (lower in dim scenes)."""
    m = droplet_mask(x.shape, center, axes, angle)[..., None]
    blurred = np.stack([gaussian_filter(x[..., c], sigma) for c in range(3)], -1)
    drop = (1 - haze) * blurred + haze * light
    return (m * drop + (1 - m) * x).astype(np.float32), m[..., 0]


def motion_kernel(length, angle_deg, supersample=8):
    """Antialiased line PSF of given length (px) and angle, normalised to sum 1."""
    size = int(np.ceil(length)) | 1
    size += 2
    big = np.zeros((size * supersample, size * supersample), np.float32)
    c = (size * supersample - 1) / 2
    t = np.deg2rad(angle_deg)
    dx, dy = np.cos(t) * (length - 1) * supersample / 2, -np.sin(t) * (length - 1) * supersample / 2
    cv2.line(big, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))),
             1.0, thickness=supersample, lineType=cv2.LINE_AA)
    k = cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)
    return (k / k.sum()).astype(np.float32)


def conv_reflect(img2d, k):
    p = max(k.shape)
    pad = np.pad(img2d, p, mode='reflect')
    out = fftconvolve(pad, k, mode='same')
    return out[p:-p, p:-p]


def motion_blur(x, length, angle):
    k = motion_kernel(length, angle)
    return np.stack([conv_reflect(x[..., c], k) for c in range(3)], -1).astype(np.float32), k


def illumination_mask(shape, mode, level, rng, qr_center=None, qr_side=165.0):
    """l(u, v) with value `level` at the QR code.

    'global'   : the whole frame is dark.
    'gradient' : a light ramp crosses the QR (0.4x `level` on the dark side, 3x on the bright side).
    'shadow'   : a lamp lights another part of the frame; the QR sits in the dark area.
    'half'     : a soft shadow edge crosses the QR: one half well lit (0.8), the other at `level`.
    """
    H, W = shape[:2]
    if mode == 'global':
        return np.full((H, W), level, np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = qr_center
    t = rng.uniform(0, 2 * np.pi)
    if mode == 'gradient':
        proj = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / qr_side   # QR spans roughly [-0.5, 0.5]
        ramp = 1 / (1 + np.exp(-4 * proj))                                  # smooth step across the QR
        return (level * (0.4 + 2.6 * ramp)).clip(0, 0.95).astype(np.float32)
    if mode == 'shadow':
        d = 1.6 * qr_side
        lx = np.clip(cx + d * np.cos(t), 0, W - 1)
        ly = np.clip(cy + d * np.sin(t), 0, H - 1)
        r = 0.6 * qr_side
        spot = np.exp(-((xx - lx) ** 2 + (yy - ly) ** 2) / (2 * r ** 2))
        return (level + (0.9 - level) * spot).astype(np.float32)
    if mode == 'half':
        proj = ((xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)) / qr_side
        step = 1 / (1 + np.exp(-proj / 0.04))          # soft edge ~ 1-2 modules wide
        return (level + (0.8 - level) * step).astype(np.float32)
    raise ValueError(mode)


def low_light(x, l):
    return (x * l[..., None]).astype(np.float32)


def sensor(x, rng, read_sigma=0.006, shot=0.0006, jpeg_q=88):
    """Signal-dependent noise + 8-bit quantisation + JPEG, applied to every degraded image."""
    var = read_sigma ** 2 + shot * np.clip(x, 0, 1)
    y = x + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(var)
    u8 = np.clip(y * 255 + 0.5, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode('.jpg', u8, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)
