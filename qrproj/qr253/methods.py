"""The six classical baselines, our three modifications, and the joint pipelines.

Every method takes a uint8 BGR image and returns a uint8 BGR image of the same size.
Processing is done on the luminance channel Y (YCrCb) so that colour shifts or
size changes never affect the QR comparison (Section 5).
"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve


# ------------------------------------------------------------------ helpers
def on_luma(fn):
    def wrapped(img_u8, **kw):
        ycc = cv2.cvtColor(img_u8.astype(np.float32) / 255.0, cv2.COLOR_BGR2YCrCb)
        ycc[..., 0] = np.clip(fn(ycc[..., 0], **kw), 0, 1)
        bgr = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        return np.clip(bgr * 255 + 0.5, 0, 255).astype(np.uint8)
    wrapped.__name__ = fn.__name__
    wrapped.luma = fn
    return wrapped


def identity(img_u8, **kw):
    return img_u8.copy()


# ============================================== A. localized spatial blur (Yun-Chen)
@on_luma
def usm(Y, sigma=2.0, alpha=1.0):
    """Eq. (3): U_a(y) = clip{y + a [y - G_s(y)]}."""
    return Y + alpha * (Y - gaussian_filter(Y, sigma))


@on_luma
def laplacian_sharpen(Y, c=0.5, pre_sigma=0.7):
    """y - c * Laplacian(G(y)); light pre-smoothing keeps noise from exploding."""
    lap = cv2.Laplacian(gaussian_filter(Y, pre_sigma) if pre_sigma > 0 else Y, cv2.CV_32F, ksize=3)
    return Y - c * lap


def local_alpha_map(Y, sigma=2.0, alpha_min=0.5, alpha_max=3.0, rho=8.0):
    """alpha(u, v) from local edge information.

    r = local high-frequency energy / local contrast. Sharp regions have high r,
    regions blurred by a droplet have low r. Low r -> stronger sharpening.
    The map is clipped to [alpha_min, alpha_max] and smoothed to avoid seams/halos."""
    detail = gaussian_filter(np.abs(Y - gaussian_filter(Y, sigma)), rho)
    mu = gaussian_filter(Y, rho)
    std = np.sqrt(np.maximum(gaussian_filter(Y * Y, rho) - mu * mu, 0))
    r = detail / (std + 0.02)
    lo, hi = np.percentile(r, 10), np.percentile(r, 90)
    s = np.clip((r - lo) / (hi - lo + 1e-6), 0, 1)
    a = alpha_min + (alpha_max - alpha_min) * (1 - s)
    return gaussian_filter(a, rho)


@on_luma
def local_usm(Y, sigma=2.0, alpha_min=0.5, alpha_max=3.0, rho=8.0):
    """Our modification: USM with a spatially varying strength alpha(u, v)."""
    a = local_alpha_map(Y, sigma, alpha_min, alpha_max, rho)
    return Y + a * (Y - gaussian_filter(Y, sigma))


# ===================================================== B. motion blur (Meng-Chi)
def _pad(Y, k):
    p = 2 * max(k.shape)
    return np.pad(Y, p, mode='reflect'), p


def _psf2otf(k, shape):
    big = np.zeros(shape, np.float64)
    kh, kw = k.shape
    big[:kh, :kw] = k
    big = np.roll(big, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(big)


@on_luma
def wiener(Y, psf=None, K=0.01):
    """Wiener deconvolution X = H* Y / (|H|^2 + K) with reflect padding."""
    Yp, p = _pad(Y, psf)
    H = _psf2otf(psf, Yp.shape)
    X = np.conj(H) * np.fft.fft2(Yp) / (np.abs(H) ** 2 + K)
    return np.real(np.fft.ifft2(X))[p:-p, p:-p]


def _rl(Y, psf, n_iter, smooth_sigma=0.0, eps=1e-4):
    Yp, p = _pad(Y, psf)
    Yp = np.maximum(Yp, 0) + eps
    k_t = psf[::-1, ::-1]
    x = np.full_like(Yp, Yp.mean())
    for _ in range(n_iter):
        est = fftconvolve(x, psf, mode='same') + eps
        x = x * fftconvolve(Yp / est, k_t, mode='same')
        if smooth_sigma > 0:            # our modification: weak smoothing between iterations
            x = gaussian_filter(x, smooth_sigma)
        x = np.clip(x, 0, 1.5)
    return x[p:-p, p:-p]


@on_luma
def richardson_lucy(Y, psf=None, n_iter=20):
    """Eq. (4): x <- x . k^T * (y / (k * x + eps))."""
    return _rl(Y, psf, n_iter, 0.0)


@on_luma
def smoothed_rl(Y, psf=None, n_iter=20, smooth_sigma=0.5):
    """Our modification: RL with mild Gaussian smoothing after every iteration."""
    return _rl(Y, psf, n_iter, smooth_sigma)


# ================================================= C. low illumination (Ting-Yu)
@on_luma
def gamma_correct(Y, gamma=0.5):
    return np.power(np.clip(Y, 0, 1), gamma)


def _clahe(Y, clip=2.0, tiles=8):
    c = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles))
    return c.apply(np.clip(Y * 255 + 0.5, 0, 255).astype(np.uint8)).astype(np.float32) / 255.0


@on_luma
def clahe(Y, clip=2.0, tiles=8):
    return _clahe(Y, clip, tiles)


def brightness_weight(Y, rho=15.0, t_lo=0.15, t_hi=0.45):
    """a(u, v): 1 in dark regions, 0 in regions that are already bright, smooth in between."""
    mu = gaussian_filter(Y, rho)
    return np.clip((t_hi - mu) / (t_hi - t_lo), 0, 1)


@on_luma
def clahe_blend(Y, clip=2.0, tiles=8, rho=15.0, t_lo=0.15, t_hi=0.45):
    """Eq. (5): x = a . CLAHE(y) + (1 - a) . y."""
    a = brightness_weight(Y, rho, t_lo, t_hi)
    return a * _clahe(Y, clip, tiles) + (1 - a) * Y


# ========================================================== D. joint pipelines
def pipeline(order, S, M, L):
    """order 'P1': L(M(S(y)))   order 'P2': M(S(L(y))).  S/M/L are (fn, params) tuples."""
    steps = {'P1': [S, M, L], 'P2': [L, S, M]}[order]

    def run(img, return_steps=False):
        out, inter = img, []
        for fn, kw in steps:
            out = fn(out, **kw)
            inter.append(out)
        return (out, inter) if return_steps else out
    return run


REGISTRY = {
    'spatial': {'None': identity, 'USM': usm, 'Laplacian': laplacian_sharpen, 'Local USM (ours)': local_usm},
    'motion': {'None': identity, 'Wiener': wiener, 'RL': richardson_lucy, 'Smoothed RL (ours)': smoothed_rl},
    'lowlight': {'None': identity, 'Gamma': gamma_correct, 'CLAHE': clahe, 'CLAHE blend (ours)': clahe_blend},
}
