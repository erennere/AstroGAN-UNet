"""Source detection and photometry with SEP, using one absolute threshold for every image, and forced
photometry: a catalogue's own apertures (from the deep image) measured in another image."""
from __future__ import annotations

import numpy as np
import pandas as pd
import sep

from astrounets.config import Eval

COLUMNS = ["x", "y", "flux", "a", "b", "theta", "radius", "kron_radius", "ellipticity",
           "ap_a", "ap_b", "ap_theta", "ap_kron", "ap_circle"]  # ap_*: the aperture the flux was measured in
sep.set_extract_pixstack(2_000_000)
sep.set_sub_object_limit(4096)


def background(image: np.ndarray, e: Eval) -> np.ndarray | None:
    """SEP background map of an image, or None if SEP cannot model it."""
    try:
        return sep.Background(np.ascontiguousarray(image, dtype=np.float64), bw=e.bkg_box_size, bh=e.bkg_box_size).back()
    except Exception:
        return None


SKY_SMOOTH_FWHM = 2.0   # source mask for sky_sigma: the 2-px smoothed image ...
SKY_MASK_NSIGMA = 2.0   # ... this many sigma above the background ...
SKY_MASK_GROW = 5       # ... grown by this many pixels (as the dataset stage masks sources)
SKY_MIN_PIXELS = 200    # fewer sky pixels left: the spread of all valid pixels is used


def _spread(values: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(values - np.median(values))))


def sky_mask(image: np.ndarray, back: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Valid pixels outside sources: sources are pixels whose 2-px smoothed value is SKY_MASK_NSIGMA x the
    smoothed noise above the background, grown by SKY_MASK_GROW pixels; two passes."""
    from scipy.ndimage import binary_dilation, gaussian_filter

    d = np.asarray(image, float) - back
    use = np.isfinite(d) if valid is None else (np.asarray(valid, bool) & np.isfinite(d))
    if use.sum() < SKY_MIN_PIXELS:
        return use
    smooth = gaussian_filter(np.where(use, d, 0.0), SKY_SMOOTH_FWHM / 2.3548)
    sky = use
    yy, xx = np.mgrid[-SKY_MASK_GROW:SKY_MASK_GROW + 1, -SKY_MASK_GROW:SKY_MASK_GROW + 1]
    disk = xx ** 2 + yy ** 2 <= SKY_MASK_GROW ** 2
    for _ in range(2):
        level = _spread(smooth[sky]) if sky.sum() >= SKY_MIN_PIXELS else _spread(smooth[use])
        sky = use & ~binary_dilation(smooth > SKY_MASK_NSIGMA * level, structure=disk)
    return sky


def sky_sigma(image: np.ndarray, back: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Pixel noise of an image measured from the image alone: the robust spread (1.4826 x MAD) of
    image - background over the sky pixels (sky_mask). The same estimator for the deep image, the noisy
    input and the reconstruction, so that each can be searched at its own noise level (for a
    reconstruction nothing else is known)."""
    d = np.asarray(image, float) - back
    use = np.isfinite(d) if valid is None else (np.asarray(valid, bool) & np.isfinite(d))
    if use.sum() < SKY_MIN_PIXELS:
        return float("nan")
    sky = sky_mask(image, back, valid)
    return _spread(d[sky]) if sky.sum() >= SKY_MIN_PIXELS else _spread(d[use])


def measure(image: np.ndarray, threshold: float, e: Eval, back: np.ndarray | None = None) -> pd.DataFrame:
    """Detect sources above `threshold` (e-/s per pixel, absolute) after subtracting a background.

    `back` is the background map to subtract; by default the image's own. To compare images of the
    same sky, pass one map (from the deep image) to every call: separately estimated backgrounds
    absorb more of the faint outer light of sources the noisier an image is, which biases fluxes.
    Returns positions, Kron flux, shape (a, b, theta), half-light radius, circularised Kron radius
    (pixels), ellipticity 1 - b/a and the aperture (ap_*) that forced() measures other images in.
    """
    data = np.ascontiguousarray(image, dtype=np.float64)
    back = background(data, e) if back is None else back
    if back is None:
        return pd.DataFrame(columns=COLUMNS)
    sub = data - back
    try:
        objects = sep.extract(sub, threshold, minarea=e.detect_minarea,
                              deblend_nthresh=e.deblend_nthresh, deblend_cont=e.deblend_cont)
    except Exception:  # SEP buffer overflows on pathological images: report no detections
        return pd.DataFrame(columns=COLUMNS)
    if len(objects) == 0:
        return pd.DataFrame(columns=COLUMNS)
    objects = objects[np.isfinite(objects["x"]) & np.isfinite(objects["y"])]
    x, y = objects["x"].astype(float), objects["y"].astype(float)
    a, b = objects["a"].astype(float), objects["b"].astype(float)
    # SEP stores theta as float32: +-pi/2 in float32 lies just outside SEP's own float64 range check
    theta = np.clip(objects["theta"].astype(float), -np.pi / 2, np.pi / 2)
    shape_ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(theta) & (a > 0) & (b > 0)
    a, theta = np.where(shape_ok, a, 1.0), np.where(shape_ok, theta, 0.0)
    b = np.where(shape_ok, np.minimum(b, a), 1.0)
    kron, _ = sep.kron_radius(sub, x, y, a, b, theta, e.kron_radius_factor)
    kron = np.where(np.isfinite(kron) & (kron > 0), kron, 0.0)
    use_circle = ~shape_ok | (kron * np.sqrt(a * b) < e.min_radius)  # degenerate shapes: circular aperture
    flux, radius = _aperture_photometry(sub, x, y, a, b, theta, kron, use_circle, e)
    # circularised Kron radius in pixels (the aperture used for the flux): kron x sqrt(a b), or the circle
    kron_radius = np.where(use_circle, e.min_radius, kron * np.sqrt(a * b))
    aperture = {"ap_a": a, "ap_b": b, "ap_theta": theta, "ap_kron": kron, "ap_circle": use_circle}
    a, b = np.where(shape_ok, a, np.nan), np.where(shape_ok, b, np.nan)
    return pd.DataFrame({"x": x, "y": y, "flux": flux, "a": a, "b": b, "theta": theta,
                         "radius": radius, "kron_radius": kron_radius, "ellipticity": 1.0 - b / a, **aperture})


def _aperture_photometry(sub, x, y, a, b, theta, kron, use_circle, e: Eval) -> tuple[np.ndarray, np.ndarray]:
    """Kron flux (ellipse of kron_factor x Kron radius, or the minimum circle) and half-light radius."""
    flux = np.zeros(len(x))
    if (~use_circle).any():
        k = ~use_circle
        flux[k], _, _ = sep.sum_ellipse(sub, x[k], y[k], a[k], b[k], theta[k], e.kron_factor * kron[k], subpix=1)
    if use_circle.any():
        k = use_circle
        flux[k], _, _ = sep.sum_circle(sub, x[k], y[k], e.min_radius, subpix=1)
    radius, _ = sep.flux_radius(sub, x, y, e.kron_radius_factor * a, 0.5, normflux=np.where(flux > 0, flux, np.nan), subpix=5)
    return flux, radius


def forced(image: np.ndarray, back: np.ndarray, catalogue: pd.DataFrame, e: Eval) -> tuple[np.ndarray, np.ndarray]:
    """(flux, half-light radius) of every catalogue source measured in `image` in the catalogue's own
    apertures, after subtracting `back`: no detection, no deblending, no matching. On the image the
    catalogue came from this reproduces its flux and radius exactly."""
    if len(catalogue) == 0:
        return np.zeros(0), np.zeros(0)
    sub = np.ascontiguousarray(image, dtype=np.float64) - back
    # writable copies: SEP refuses read-only buffers (pandas hands out read-only views)
    c = {k: np.array(catalogue[k], dtype=np.float64) for k in ("x", "y", "ap_a", "ap_b", "ap_theta", "ap_kron")}
    return _aperture_photometry(sub, c["x"], c["y"], c["ap_a"], c["ap_b"], c["ap_theta"], c["ap_kron"],
                                np.array(catalogue["ap_circle"], dtype=bool), e)
