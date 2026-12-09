"""Image and catalogue metrics, per sample and aggregated."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from astrounets.config import Eval
from astrounets.evaluate.detect import background, forced, measure, sky_sigma
from astrounets.evaluate.match import match

JY_PER_FLAM_A2 = 1e23 / 2.99792458e18  # f_nu[Jy] = f_lambda * lambda^2 * this


def ab_mag(flux_e_s, photflam: float, photplam: float):
    """AB magnitude of a count rate (e-/s) from the PHOTFLAM/PHOTPLAM header keywords."""
    flux = np.asarray(flux_e_s, float)
    jansky = flux * photflam * photplam ** 2 * JY_PER_FLAM_A2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(jansky > 0, -2.5 * np.log10(jansky) + 8.90, np.nan)


def ssim(x: np.ndarray, y: np.ndarray, win_size: int = 11, win_sigma: float = 1.5, k1: float = 0.01, k2: float = 0.03) -> float:
    """Mean SSIM with a Gaussian window (Wang et al. 2004); dynamic range from the reference x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    span = x.max() - x.min()
    if span == 0:
        return float("nan")
    c1, c2 = (k1 * span) ** 2, (k2 * span) ** 2

    def blur(a):
        return gaussian_filter(a, win_sigma, truncate=(win_size // 2) / win_sigma)

    mx, my = blur(x), blur(y)
    vx, vy = np.maximum(blur(x * x) - mx ** 2, 0), np.maximum(blur(y * y) - my ** 2, 0)
    cov = blur(x * y) - mx * my
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return float(np.mean(s))


def compare(clean: np.ndarray, noisy: np.ndarray, rec: np.ndarray, threshold: float, e: Eval,
            photflam: float, photplam: float) -> tuple[dict, pd.DataFrame]:
    """Detect in all three images with the same absolute threshold and the same background (estimated
    on the deep image) and match to the deep image. Forced photometry besides: every deep-image source
    measured in its own aperture in the noisy input and the reconstruction (*_forced_* columns), so
    photometry is compared on the same sources and apertures, free of detection and deblending."""
    back = background(clean, e)
    true = measure(clean, threshold, e, back)
    found = {"rec": measure(rec, threshold, e, back), "noisy": measure(noisy, threshold, e, back)}
    sources = pd.DataFrame({
        "x": true["x"].to_numpy(float), "y": true["y"].to_numpy(float),
        "flux_true": true["flux"].to_numpy(float), "radius_true": true["radius"].to_numpy(float),
        "kron_radius_true": true["kron_radius"].to_numpy(float), "ellipticity_true": true["ellipticity"].to_numpy(float),
    })
    sources["mag_true"] = ab_mag(sources["flux_true"], photflam, photplam)
    sample = {"n_true": len(true), "range": float(clean.max() - clean.min())}
    for kind, image in (("rec", rec), ("noisy", noisy)):
        flux, radius = forced(image, back, true, e)
        sources[f"flux_forced_{kind}"], sources[f"radius_forced_{kind}"] = flux, radius
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = flux / sources["flux_true"].to_numpy(float)
            sources[f"dmag_forced_{kind}"] = np.where(ratio > 0, -2.5 * np.log10(ratio), np.nan)
    for kind, cat in found.items():
        i_true, i_found = match(true[["x", "y"]].to_numpy(), cat[["x", "y"]].to_numpy(), e.match_radius)
        for col in ("flux", "radius", "kron_radius", "ellipticity"):
            values = np.full(len(sources), np.nan)
            values[i_true] = cat[col].to_numpy(float)[i_found]
            sources[f"{col}_{kind}"] = values
        matched = np.zeros(len(sources), bool)
        matched[i_true] = True
        sources[f"matched_{kind}"] = matched
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = sources[f"flux_{kind}"] / sources["flux_true"]
            sources[f"dmag_{kind}"] = np.where((ratio > 0) & matched, -2.5 * np.log10(ratio), np.nan)
        image = rec if kind == "rec" else noisy
        sample.update({
            f"n_{kind}": len(cat), f"tp_{kind}": len(i_true),
            f"mse_{kind}": float(np.mean((image.astype(float) - clean) ** 2)),
            f"ssim_{kind}": ssim(clean, image),
        })
    return sample, sources


# The reconstruction is also searched at higher thresholds (these factors x eval.detect_nsigma x its own
# noise): its leftover errors are smooth and correlated, so its pixel noise understates them and the
# standard threshold lets spurious blobs through. equal_purity() picks the lowest of these thresholds at
# which its purity reaches the noisy input's and reports the completeness there.
OWN_LADDER = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)


def compare_own(clean: np.ndarray, noisy: np.ndarray, rec: np.ndarray, valid: np.ndarray, e: Eval,
                photflam: float, photplam: float) -> tuple[dict, pd.DataFrame]:
    """Detection at each image's own noise level: the deep image, the noisy input and the reconstruction
    are each searched at eval.detect_nsigma x their own sky noise (sky_sigma), as one would search them
    without knowing the others. The deep image's sources at its own (low) noise are the truth, so a
    reconstruction can show sources the noisy input misses, and every detection it makes that is not in
    the deep image counts against its purity. One background (from the deep image) for all three."""
    back = background(clean, e)
    sample = {"nsigma_own": e.detect_nsigma}
    images = {"deep": clean, "noisy": noisy, "rec": rec}
    for name, image in images.items():
        sample[f"sigma_own_{name}"] = sky_sigma(image, back, valid) if back is not None else float("nan")
    if back is None or not np.isfinite(sample["sigma_own_deep"]):
        sample.update({"n_true_own": 0, **{f"{k}_own_{kind}": 0 for k in ("n", "tp") for kind in ("rec", "noisy")},
                       **{f"{k}_own_rec_t{i}": 0 for k in ("n", "tp") for i in range(len(OWN_LADDER))}})
        return sample, pd.DataFrame(columns=["x", "y", "flux_true", "mag_true", "matched_rec", "matched_noisy",
                                             *(f"matched_rec_t{i}" for i in range(len(OWN_LADDER)))])
    true = measure(clean, e.detect_nsigma * sample["sigma_own_deep"], e, back)
    sources = pd.DataFrame({"x": true["x"].to_numpy(float), "y": true["y"].to_numpy(float),
                            "flux_true": true["flux"].to_numpy(float)})
    sources["mag_true"] = ab_mag(sources["flux_true"], photflam, photplam)
    sample["n_true_own"] = len(true)
    for kind in ("rec", "noisy"):
        sigma = sample[f"sigma_own_{kind}"]
        cat = measure(images[kind], e.detect_nsigma * sigma, e, back) if np.isfinite(sigma) else pd.DataFrame(columns=["x", "y"])
        i_true, _ = match(true[["x", "y"]].to_numpy(), cat[["x", "y"]].to_numpy(), e.match_radius)
        matched = np.zeros(len(sources), bool)
        matched[i_true] = True
        sources[f"matched_{kind}"] = matched
        sample[f"n_own_{kind}"], sample[f"tp_own_{kind}"] = len(cat), len(i_true)
    sigma = sample["sigma_own_rec"]
    for i, factor in enumerate(OWN_LADDER):
        if i == 0:
            n, tp, matched = sample["n_own_rec"], sample["tp_own_rec"], sources["matched_rec"].to_numpy(bool)
        else:
            cat = measure(rec, factor * e.detect_nsigma * sigma, e, back) if np.isfinite(sigma) else pd.DataFrame(columns=["x", "y"])
            i_true, _ = match(true[["x", "y"]].to_numpy(), cat[["x", "y"]].to_numpy(), e.match_radius)
            matched = np.zeros(len(sources), bool)
            matched[i_true] = True
            n, tp = len(cat), len(i_true)
        sources[f"matched_rec_t{i}"] = matched
        sample[f"n_own_rec_t{i}"], sample[f"tp_own_rec_t{i}"] = n, tp
    return sample, sources


def equal_purity(samples: pd.DataFrame) -> dict:
    """The reconstruction at the lowest OWN_LADDER threshold whose purity reaches the noisy input's purity
    (both against the deep image at its own noise): index into the ladder, threshold in units of the
    reconstruction's own noise, completeness and purity there. NaN (index -1) if no threshold reaches it."""
    none = {"eqpur_index": -1, "eqpur_nsigma_rec": float("nan"), "completeness_eqpur_rec": float("nan"),
            "purity_eqpur_rec": float("nan")}
    if "tp_own_rec_t0" not in samples or len(samples) == 0 or samples["n_true_own"].sum() == 0:
        return none
    found = samples["n_own_noisy"].sum()
    if not found:
        return none
    target = samples["tp_own_noisy"].sum() / found
    nsigma = float(samples["nsigma_own"].iloc[0]) if "nsigma_own" in samples else float("nan")
    for i, factor in enumerate(OWN_LADDER):
        n, tp = samples[f"n_own_rec_t{i}"].sum(), samples[f"tp_own_rec_t{i}"].sum()
        if n and tp / n >= target:
            return {"eqpur_index": i, "eqpur_nsigma_rec": factor * nsigma,
                    "completeness_eqpur_rec": float(tp / samples["n_true_own"].sum()), "purity_eqpur_rec": float(tp / n)}
    return none


MIN_SOURCES = 10  # fewer measured sources give no bias or scatter (one source has scatter 0)


def _robust(values: np.ndarray) -> tuple[float, float]:
    """Median and robust scatter (1.4826 MAD) of the finite values; NaN for fewer than MIN_SOURCES."""
    v = values[np.isfinite(values)]
    if v.size < MIN_SOURCES:
        return float("nan"), float("nan")
    med = float(np.median(v))
    return med, float(1.4826 * np.median(np.abs(v - med)))


def summarise(samples: pd.DataFrame, sources: pd.DataFrame) -> dict:
    """Measures for the reconstruction and, for reference, the noisy input."""
    out = {"n_samples": int(len(samples)), "n_true_sources": int(samples["n_true"].sum())}
    for kind in ("rec", "noisy"):
        tp, n_true, n_found = samples[f"tp_{kind}"].sum(), samples["n_true"].sum(), samples[f"n_{kind}"].sum()
        bias, scatter = _robust(sources[f"dmag_{kind}"].to_numpy(float)) if len(sources) else (float("nan"),) * 2
        m = sources[f"matched_{kind}"].to_numpy(bool) if len(sources) else np.zeros(0, bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_err = np.abs(sources[f"radius_{kind}"].to_numpy(float)[m] / sources["radius_true"].to_numpy(float)[m] - 1)
            e_err = np.abs(sources[f"ellipticity_{kind}"].to_numpy(float)[m] - sources["ellipticity_true"].to_numpy(float)[m])
        # PSNR per crop (its own deep-image range), then the median: a few bright crops with large
        # absolute errors no longer decide the number for all crops
        with np.errstate(divide="ignore", invalid="ignore"):
            psnr = 10 * np.log10(samples["range"].to_numpy(float) ** 2 / samples[f"mse_{kind}"].to_numpy(float))
        psnr = psnr[np.isfinite(psnr)]
        out.update(_forced_measures(sources, kind))
        out.update(_own_measures(samples, kind))
        out.update({
            f"completeness_{kind}": float(tp / n_true) if n_true else float("nan"),
            f"purity_{kind}": float(tp / n_found) if n_found else float("nan"),
            f"flux_bias_{kind}": bias,
            f"flux_scatter_{kind}": scatter,
            f"radius_error_{kind}": float(np.nanmedian(r_err)) if np.isfinite(r_err).any() else float("nan"),
            f"ellipticity_error_{kind}": float(np.nanmedian(e_err)) if np.isfinite(e_err).any() else float("nan"),
            f"ssim_{kind}": float(samples[f"ssim_{kind}"].mean()),
            f"psnr_{kind}": float(np.median(psnr)) if psnr.size else float("nan"),
        })
    return out


def _own_measures(samples: pd.DataFrame, kind: str) -> dict:
    """Detection at each image's own noise level (compare_own): completeness against the deep image's
    sources at its own noise, purity, and the median noise of the image relative to the noisy input."""
    if f"tp_own_{kind}" not in samples or len(samples) == 0:
        return {f"{k}_own_{kind}": float("nan") for k in ("completeness", "purity", "sigma_ratio")}
    tp, n_true, n_found = samples[f"tp_own_{kind}"].sum(), samples["n_true_own"].sum(), samples[f"n_own_{kind}"].sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (samples[f"sigma_own_{kind}"] / samples["sigma_own_noisy"]).to_numpy(float)
    ratio = ratio[np.isfinite(ratio)]
    out = {f"completeness_own_{kind}": float(tp / n_true) if n_true else float("nan"),
           f"purity_own_{kind}": float(tp / n_found) if n_found else float("nan"),
           f"sigma_ratio_own_{kind}": float(np.median(ratio)) if ratio.size else float("nan")}
    if kind == "rec":
        out.update(equal_purity(samples))
    return out


def _forced_measures(sources: pd.DataFrame, kind: str) -> dict:
    """Forced photometry over every deep-image source: Δmag bias and robust scatter, the share of sources
    whose forced flux is not positive (no magnitude), median |radius / true radius - 1|."""
    if len(sources) == 0 or f"dmag_forced_{kind}" not in sources:
        return {f"forced_{k}_{kind}": float("nan") for k in ("flux_bias", "flux_scatter", "nonpositive", "radius_error")}
    dmag = sources[f"dmag_forced_{kind}"].to_numpy(float)
    bias, scatter = _robust(dmag)
    with np.errstate(divide="ignore", invalid="ignore"):
        r_err = np.abs(sources[f"radius_forced_{kind}"].to_numpy(float) / sources["radius_true"].to_numpy(float) - 1)
    return {f"forced_flux_bias_{kind}": bias, f"forced_flux_scatter_{kind}": scatter,
            f"forced_nonpositive_{kind}": float(np.mean(~np.isfinite(dmag))),
            f"forced_radius_error_{kind}": float(np.nanmedian(r_err)) if np.isfinite(r_err).any() else float("nan")}


def crop_groups(samples: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row masks of the evaluation groups: every crop, sparse crops and crowded crops (empty groups left out)."""
    crowded = samples["crowded"].to_numpy(bool) if "crowded" in samples else np.zeros(len(samples), bool)
    groups = {"overall": np.ones(len(samples), bool), "sparse": ~crowded, "crowded": crowded}
    return {name: mask for name, mask in groups.items() if name == "overall" or mask.any()}


def summary(samples: pd.DataFrame, sources: pd.DataFrame, mag_bins: list[float],
            own: pd.DataFrame | None = None) -> dict:
    groups = {}
    for name, mask in crop_groups(samples).items():
        part = samples[mask]
        groups[name] = summarise(part, sources[sources["sample_id"].isin(part["sample_id"])] if len(sources) else sources)
    overall = groups["overall"]
    per_ratio = []
    for ratio, group in samples.groupby("ratio"):
        row = summarise(group, sources[sources["sample_id"].isin(group["sample_id"])])
        per_ratio.append({"ratio": float(ratio), **row})
    per_mag = []
    eq_index = overall.get("eqpur_index", -1)
    for lo, hi in zip(mag_bins[:-1], mag_bins[1:]):
        sel = (sources["mag_true"] >= lo) & (sources["mag_true"] < hi)
        row = {"mag_lo": lo, "mag_hi": hi, "n": int(sel.sum())}
        for kind in ("rec", "noisy"):
            row[f"completeness_{kind}"] = float(sources.loc[sel, f"matched_{kind}"].mean()) if sel.any() else float("nan")
            row[f"flux_bias_{kind}"], row[f"flux_scatter_{kind}"] = _robust(sources.loc[sel, f"dmag_{kind}"].to_numpy(float))
            if f"dmag_forced_{kind}" in sources:
                row[f"forced_flux_bias_{kind}"], row[f"forced_flux_scatter_{kind}"] = _robust(
                    sources.loc[sel, f"dmag_forced_{kind}"].to_numpy(float))
        if own is not None and len(own):
            sel_own = (own["mag_true"] >= lo) & (own["mag_true"] < hi)
            row["n_own"] = int(sel_own.sum())
            for kind in ("rec", "noisy"):
                row[f"completeness_own_{kind}"] = float(own.loc[sel_own, f"matched_{kind}"].mean()) if sel_own.any() else float("nan")
            col = f"matched_rec_t{eq_index}"
            row["completeness_eqpur_rec"] = (float(own.loc[sel_own, col].mean())
                                             if eq_index >= 0 and col in own and sel_own.any() else float("nan"))
        per_mag.append(row)
    # ranking measures per group: <measure>_<group>, guard_ok_<group>, n_samples_<group>; beats_noisy_<group>:
    # forced flux scatter of the reconstruction at most that of the noisy input (reported, not a filter)
    ranking = {}
    for name, g in groups.items():
        ranking.update({
            f"flux_scatter_{name}": g["flux_scatter_rec"],
            f"flux_bias_{name}": abs(g["flux_bias_rec"]),
            f"forced_flux_scatter_{name}": g["forced_flux_scatter_rec"],
            f"forced_flux_bias_{name}": abs(g["forced_flux_bias_rec"]),
            f"forced_radius_error_{name}": g["forced_radius_error_rec"],
            f"ssim_{name}": g["ssim_rec"],
            f"radius_error_{name}": g["radius_error_rec"],
            f"ellipticity_error_{name}": g["ellipticity_error_rec"],
            f"guard_ok_{name}": bool(g["completeness_rec"] >= g["completeness_noisy"] and g["purity_rec"] >= g["purity_noisy"]),
            f"beats_noisy_{name}": bool(g["forced_flux_scatter_rec"] <= g["forced_flux_scatter_noisy"]),
            f"n_samples_{name}": g["n_samples"],
        })
    return {"overall": overall, "groups": groups, "per_ratio": per_ratio, "per_mag": per_mag, "ranking": ranking}
