"""`astrounets realtest`: the final model on real shallow images, against deep images of the same sky.

The evaluation simulates shorter exposures by adding white noise to deep images. Here the noisy input is
a real short exposure instead:

  pairs     two F160W images of `realtest.split` from different visits (so that no exposure is in both)
            whose centres are within `realtest.max_separation`, the deep one with at least
            `realtest.min_ratio` x the exposure per pixel (median crop exposure in the dataset table);
            at most `max_per_tile` pairs per sky tile and `max_per_deep` per deep image, each shallow
            image once, the largest exposure ratios first, at most `max_pairs`
  per pair  the deep image is resampled onto the shallow image's pixel grid (WCS, bilinear; both are
            drizzled to the same pixel scale, so e-/s per pixel stay e-/s per pixel), aligned on bright
            sources found in both (median offset) and the shallow image's sky level matched to it. The
            shallow image is denoised whole, as `astrounets denoise` does.
  controls  the same deep image with white noise added up to the real shallow image's pixel noise (sim:
            the evaluation's simulation at the real image's noise level), and with noise of the real
            image's neighbour correlation along x and y as well (sim_corr: white noise smoothed with a
            3-pixel kernel per axis), each denoised the same way. Where the model does well on sim but
            not on the real image, the difference is the real noise, not the comparison (PSF, alignment,
            variable sources, persistence affect the controls alike); sim_corr shows how much of it the
            correlation of neighbouring pixels explains.
  crops     both are cut into patch-size crops where both images have data, and every crop is measured
            as in the evaluation (compare, compare_own) with clean = the deep image. A crop's ratio is
            the noise ratio (sigma_noisy / sigma_deep)^2 rounded to a power of 2, as the evaluation's
            ratio gamma (noisy noise = sigma_deep x sqrt(gamma), sigma_deep on the deep image's own pixels:
            resampling lowers it); ratio_exposure is the ratio of the two
            weight maps. Crowded: less than dataset.crowded_sky_fraction empty sky in the deep image,
            with the dataset stage's source mask.

Results in <runs>/_workflow/realtest/: real/, sim/ and sim_corr/ in the layout of an evaluation (samples.parquet,
sources.parquet, sources_own.parquet, examples.npz, summary.json, plots/ with the hexbins), pairs.csv
(one row per pair: offsets, noise levels, noise correlation, crops) and summary.json (the summaries),
pairs/<shallow>_<deep>.png (real shallow | its reconstruction | deep | control | its reconstruction).

Limits: the deep image is not noise-free and its noise is independent of the shallow image's (in the
simulation the noisy input contains the deep image's noise); the two visits can differ in PSF, in
variable sources and in detector artefacts; the alignment is a single offset per pair.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from astrounets.config import Config
from astrounets.files import atomic, write_csv, write_json, write_parquet

log = logging.getLogger(__name__)

MATCH_RADIUS = 4.0    # px: bright sources of the two images within this distance are the same source
MIN_MATCHES = 5       # fewer matched bright sources: the WCS is trusted as it is
MIN_SKY_PIXELS = 1000  # fewer empty-sky pixels in the overlap: no sky offset
INPUTS = {"real": ("shallow", "rec"), "sim": ("sim", "rec_sim"),  # evaluation folder: (noisy, reconstruction)
          "sim_corr": ("sim_corr", "rec_sim_corr")}
MAX_CORRELATION = 0.7  # the largest neighbour correlation a 3-pixel kernel [a, 1, a] gives (a = 1/sqrt(2))


def realtest_dir(cfg: Config) -> Path:
    from astrounets.workflow import workflow_dir

    return workflow_dir(cfg) / "realtest"


# --------------------------------------------------------------------------------------- pairs
def find_pairs(cfg: Config) -> pd.DataFrame:
    """Shallow/deep image pairs of the same sky, chosen as described in the module docstring."""
    from scipy.spatial import cKDTree

    r = cfg.realtest
    meta = pd.read_parquet(cfg.mast_dir / "metadata.parquet")
    crops = pd.read_parquet(cfg.dataset_dir("all") / "crops.parquet")
    per_image = crops.groupby("image_id").agg(
        t_pix=("exptime", "median"), crowded_share=("crowded", "mean"), file=("path", "first"),
        photflam=("photflam", "median"), photplam=("photplam", "median"))
    meta = meta.assign(image_id=meta["id"].str.upper()).join(per_image, on="image_id", how="inner")
    meta = meta[meta["split"] == r.split].reset_index(drop=True)
    if len(meta) < 2:
        return pd.DataFrame()
    ra, dec = np.radians(meta["ra"].to_numpy(float)), np.radians(meta["dec"].to_numpy(float))
    xyz = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], 1)
    rows = []
    for i, j in cKDTree(xyz).query_pairs(2 * np.sin(np.radians(r.max_separation / 3600) / 2)):
        a, b = meta.iloc[i], meta.iloc[j]
        shallow, deep = (a, b) if a["t_pix"] <= b["t_pix"] else (b, a)
        if shallow["image_id"][:6] == deep["image_id"][:6]:  # same visit: the deep image may hold the shallow exposure
            continue
        ratio = deep["t_pix"] / shallow["t_pix"]
        if ratio < r.min_ratio:
            continue
        sep = float(np.degrees(np.arccos(np.clip(xyz[i] @ xyz[j], -1, 1))) * 3600)
        rows.append({"shallow": shallow["image_id"], "deep": deep["image_id"], "shallow_path": shallow["file"],
                     "deep_path": deep["file"], "t_shallow": shallow["t_pix"], "t_deep": deep["t_pix"],
                     "ratio_exposure": ratio, "separation": sep, "tile": shallow["tile"],
                     "pi_shallow": shallow["pi"], "pi_deep": deep["pi"], "target": shallow["target"],
                     "photflam": shallow["photflam"], "photplam": shallow["photplam"],
                     "crowded_share": max(shallow["crowded_share"], deep["crowded_share"])})
    if not rows:
        return pd.DataFrame()
    cand = pd.DataFrame(rows).sort_values(["ratio_exposure", "separation"], ascending=[False, True])
    chosen, used_shallow, per_deep, per_tile = [], set(), {}, {}
    for _, row in cand.iterrows():
        if (row["shallow"] in used_shallow or per_deep.get(row["deep"], 0) >= r.max_per_deep
                or per_tile.get(row["tile"], 0) >= r.max_per_tile):
            continue
        chosen.append(row)
        used_shallow.add(row["shallow"])
        per_deep[row["deep"]] = per_deep.get(row["deep"], 0) + 1
        per_tile[row["tile"]] = per_tile.get(row["tile"], 0) + 1
        if len(chosen) >= r.max_pairs:
            break
    return pd.DataFrame(chosen).reset_index(drop=True)


# ---------------------------------------------------------------------------------- one pair
def resample(image: np.ndarray, src_wcs, dst_wcs, shape: tuple[int, int], shift=(0.0, 0.0), order: int = 1) -> np.ndarray:
    """`image` (on src_wcs) on the pixel grid of dst_wcs, NaN outside it. shift = (dy, dx) in dst pixels
    moves the result: dst pixel (y, x) takes the value from where (y - dy, x - dx) lies."""
    from scipy.ndimage import map_coordinates

    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(float)
    world = dst_wcs.pixel_to_world_values(xx - shift[1], yy - shift[0])
    del yy, xx
    sx, sy = src_wcs.world_to_pixel_values(*world)
    del world
    data = np.where(np.isfinite(image), image, 0.0).astype(float)
    out = map_coordinates(data, [sy, sx], order=order, mode="nearest")  # outside the image: see `inside`
    if order > 0:  # a pixel interpolated partly from no-data pixels: no data as well
        holes = map_coordinates((~np.isfinite(image)).astype(float), [sy, sx], order=order, mode="nearest")
        out[holes > 1e-3] = np.nan
    inside = (sx >= -0.5) & (sx <= image.shape[1] - 0.5) & (sy >= -0.5) & (sy <= image.shape[0] - 0.5)
    return np.where(inside, out, np.nan).astype(np.float32)


def _bright(image: np.ndarray, valid: np.ndarray, nsigma: float, e) -> np.ndarray:
    from astrounets.evaluate.detect import background, measure, sky_sigma

    data = np.where(valid, image, np.median(image[valid])).astype(np.float64)
    back = background(data, e)
    if back is None:
        return np.zeros((0, 2))
    sigma = sky_sigma(data, back, valid)
    if not np.isfinite(sigma):
        return np.zeros((0, 2))
    return measure(data, nsigma * sigma, e, back)[["x", "y"]].to_numpy(float)


def align(shallow: np.ndarray, deep_on_grid: np.ndarray, valid: np.ndarray, nsigma: float, e) -> dict:
    """Offset (dy, dx) in pixels that moves the deep image onto the shallow one: median offset of bright
    sources found in both within MATCH_RADIUS; zero if fewer than MIN_MATCHES match."""
    from scipy.spatial import cKDTree

    a, b = _bright(shallow, valid, nsigma, e), _bright(deep_on_grid, valid, nsigma, e)
    none = {"dy": 0.0, "dx": 0.0, "n_align": 0, "align_rms": float("nan")}
    if len(a) < MIN_MATCHES or len(b) < MIN_MATCHES:
        return none
    dist, idx = cKDTree(b).query(a, distance_upper_bound=MATCH_RADIUS)
    ok = np.isfinite(dist)
    if ok.sum() < MIN_MATCHES:
        return {**none, "n_align": int(ok.sum())}
    d = a[ok] - b[idx[ok]]
    dx, dy = np.median(d[:, 0]), np.median(d[:, 1])
    rms = float(np.sqrt(np.median((d[:, 0] - dx) ** 2 + (d[:, 1] - dy) ** 2)))
    return {"dy": float(dy), "dx": float(dx), "n_align": int(ok.sum()), "align_rms": rms}


def correlation(residual: np.ndarray, use: np.ndarray) -> tuple[float, float]:
    """Correlation of neighbouring pixels of a noise image along x and along y (0: white noise)."""
    d = np.where(use, residual - np.median(residual[use]), 0.0)
    out = []
    for a, b, m in ((d[:, :-1], d[:, 1:], use[:, :-1] & use[:, 1:]), (d[:-1], d[1:], use[:-1] & use[1:])):
        out.append(float(np.sum(a * b * m) / np.sqrt(np.sum(a * a * m) * np.sum(b * b * m))))
    return out[0], out[1]


def kernel_weight(c: float) -> float:
    """a of the kernel [a, 1, a] whose smoothing gives white noise a neighbour correlation c."""
    c = float(np.clip(c, 0.0, MAX_CORRELATION - 1e-6))
    return 0.0 if c == 0 else (1 - np.sqrt(1 - 2 * c * c)) / (2 * c)


def correlated_noise(rng: np.random.Generator, shape: tuple[int, int], cx: float, cy: float) -> np.ndarray:
    """Gaussian noise of unit spread whose neighbours correlate by cx along x and cy along y."""
    from scipy.ndimage import convolve1d

    ax, ay = kernel_weight(cx), kernel_weight(cy)
    n = convolve1d(convolve1d(rng.normal(0.0, 1.0, shape), [ax, 1, ax], axis=1, mode="wrap"), [ay, 1, ay], axis=0,
                   mode="wrap")
    return n / np.sqrt((1 + 2 * ax * ax) * (1 + 2 * ay * ay))


def prepare_pair(cfg: Config, model, row: dict, seed: int = 0) -> dict | None:
    """The deep image on the shallow image's grid (aligned, sky matched), the shallow image, the controls
    (deep + white or correlated noise up to the shallow image's noise), the reconstructions, the joint valid mask,
    the deep image's source mask (as the dataset stage makes it), the exposure ratio per pixel and the
    noise diagnostics of the pair. None if the images share less than one crop of sky."""
    from astropy.wcs import WCS

    from astrounets.data.dataset import measure_background, source_mask
    from astrounets.evaluate.detect import background, sky_mask, sky_sigma
    from astrounets.infer import read_fits, to_electrons_per_second

    e, ps = cfg.eval, cfg.dataset.patch_size
    fs = read_fits(cfg.mast_dir / row["shallow_path"], cfg.dataset.hdu, cfg.dataset.weight_hdu)
    fd = read_fits(cfg.mast_dir / row["deep_path"], cfg.dataset.hdu, cfg.dataset.weight_hdu)
    shallow = fs["image"] * to_electrons_per_second(fs)[0]
    deep = np.where(model.no_data_mask(fd["image"], fd["weight"]), np.nan, fd["image"] * to_electrons_per_second(fd)[0])
    ws, wd = WCS(fs["header"]).celestial, WCS(fd["header"]).celestial
    hole_s = model.no_data_mask(shallow, fs["weight"])
    first = resample(deep, wd, ws, shallow.shape)
    valid = ~hole_s & np.isfinite(first)
    if valid.sum() < ps ** 2:
        return None
    shift = align(shallow, first, valid, cfg.realtest.align_nsigma, e)
    del first
    on_grid = resample(deep, wd, ws, shallow.shape, (shift["dy"], shift["dx"]))
    valid = ~hole_s & np.isfinite(on_grid)
    if valid.sum() < ps ** 2:
        return None
    ratio_map = None
    if fs["weight"] is not None and fd["weight"] is not None:
        w = resample(np.where(np.isfinite(fd["weight"]), fd["weight"], 0.0), wd, ws, shallow.shape,
                     (shift["dy"], shift["dx"]))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio_map = np.where(valid & (fs["weight"] > 0), w / fs["weight"], np.nan).astype(np.float32)
    # the deep image's noise on its own pixels: resampling averages neighbouring pixels and lowers it
    covered_d = np.isfinite(deep)
    native = np.where(covered_d, deep, float(np.median(deep[covered_d]))).astype(np.float64)
    back_d = background(native, e)
    sigma_native = sky_sigma(native, back_d, covered_d) if back_d is not None else float("nan")
    del deep, fd, native, back_d
    deep_f = np.where(valid, on_grid, 0.0).astype(np.float32)  # 0 = no data, as in the dataset stage
    del on_grid
    maps = measure_background(deep_f, cfg.dataset)
    if maps is None:
        return None
    sources = source_mask(deep_f, maps[0], maps[1], ~valid, cfg.dataset)
    sky = valid & ~sources
    # sky levels: the two visits were sky-subtracted separately; match the shallow image to the deep one
    offset = float(np.median((shallow - deep_f)[sky])) if sky.sum() >= MIN_SKY_PIXELS else 0.0
    shallow = np.where(hole_s, shallow, shallow - offset).astype(np.float32)
    deep_f = np.where(valid, deep_f, float(np.median(deep_f[valid]))).astype(np.float32)
    back = background(deep_f, e)
    back = back if back is not None else np.full(deep_f.shape, float(np.median(deep_f[sky])))
    sigma_deep, sigma_shallow = sky_sigma(deep_f, back, valid), sky_sigma(shallow, back, valid)
    # neighbour correlation of the noise, on sky far from sources: the difference shallow - deep holds
    # both images' noise; the deep image's share (its own correlation) is taken out
    strict = sky_mask(deep_f, back, valid) & np.isfinite(shallow)
    diff_x, diff_y = correlation(shallow - deep_f, strict)
    deep_x, deep_y = correlation(deep_f - back, strict)
    var_s, var_d = sigma_shallow ** 2, sigma_deep ** 2
    cx, cy = ((c * (var_s + var_d) - cd * var_d) / var_s for c, cd in ((diff_x, deep_x), (diff_y, deep_y)))
    rng = np.random.default_rng(seed)
    add = float(np.sqrt(max(var_s - var_d, 0.0)))
    sim = np.where(valid, deep_f + add * rng.normal(0.0, 1.0, deep_f.shape), shallow).astype(np.float32)
    sim_corr = np.where(valid, deep_f + add * correlated_noise(rng, deep_f.shape, cx, cy), shallow).astype(np.float32)
    kw = {"overlap": cfg.denoise.overlap, "batch_size": cfg.denoise.batch_size}
    covered = np.where(valid, 1.0, 0.0).astype(np.float32)
    rec = model.denoise(shallow, fs["weight"], **kw).astype(np.float32)
    rec_sim = model.denoise(sim, covered, **kw).astype(np.float32)
    rec_sim_corr = model.denoise(sim_corr, covered, **kw).astype(np.float32)
    noise = {"sigma_deep": sigma_deep, "sigma_deep_native": sigma_native, "sigma_shallow": sigma_shallow,
             "ratio_noise": var_s / sigma_native ** 2 if sigma_native > 0 else float("nan"),
             "sigma_rec": sky_sigma(rec, back, valid), "sigma_rec_sim": sky_sigma(rec_sim, back, valid),
             "sigma_rec_sim_corr": sky_sigma(rec_sim_corr, back, valid),
             "corr_x_shallow": cx, "corr_y_shallow": cy, "corr_x_deep": deep_x, "corr_y_deep": deep_y}
    return {"deep": deep_f, "shallow": shallow, "rec": rec, "sim": sim, "rec_sim": rec_sim, "sim_corr": sim_corr,
            "rec_sim_corr": rec_sim_corr, "valid": valid,
            "sources": sources, "ratio_map": ratio_map, "photflam": float(row["photflam"]),
            "photplam": float(row["photplam"]), "sky_offset": offset, **shift, **noise}


def crop_starts(valid: np.ndarray, size: int, min_valid: float) -> list[tuple[int, int]]:
    """Top-left corners of non-overlapping size x size crops with at least min_valid of their pixels valid."""
    h, w = valid.shape
    return [(y, x) for y in range(0, h - size + 1, size) for x in range(0, w - size + 1, size)
            if valid[y:y + size, x:x + size].mean() >= min_valid]


def measure_pair(cfg: Config, prepared: dict, pair_id: int, noisy_key: str, rec_key: str,
                 keep_examples: int) -> tuple[list, list, list, list]:
    """Every crop of a prepared pair measured as in the evaluation, with `noisy_key` as the noisy input
    and `rec_key` as its reconstruction; `keep_examples` crops (those with the most deep-image sources)
    kept as examples."""
    from astrounets.evaluate.detect import background, sky_sigma
    from astrounets.evaluate.metrics import compare, compare_own

    e, size = cfg.eval, cfg.dataset.patch_size
    samples, sources, own, kept = [], [], [], []
    for k, (y, x) in enumerate(crop_starts(prepared["valid"], size, cfg.dataset.min_valid_fraction)):
        sl = (slice(y, y + size), slice(x, x + size))
        valid = prepared["valid"][sl]
        clean, noisy, rec = (prepared[name][sl].astype(np.float64) for name in ("deep", noisy_key, rec_key))
        sky_level = float(np.median(clean[valid]))
        for image in (clean, noisy, rec):
            image[~valid] = sky_level  # no data: the same flat background in all three images
        back = background(clean, e)
        if back is None:
            continue
        sigma = sky_sigma(noisy, back, valid)
        sigma_deep = sky_sigma(clean, back, valid)
        if not (np.isfinite(sigma) and sigma > 0 and np.isfinite(sigma_deep) and sigma_deep > 0):
            continue
        # as gamma in the evaluation: against the deep image's noise on its own pixels
        ratio_noise = (sigma / sigma_deep) ** 2 * (prepared["sigma_deep"] / prepared["sigma_deep_native"]) ** 2
        ratio_exposure = float(np.nanmedian(prepared["ratio_map"][sl])) if prepared["ratio_map"] is not None else float("nan")
        sky_fraction = float((valid & ~prepared["sources"][sl]).sum() / valid.sum())
        crowded = sky_fraction < cfg.dataset.crowded_sky_fraction
        threshold = e.detect_nsigma * sigma
        sample, src = compare(clean, noisy, rec, threshold, e, prepared["photflam"], prepared["photplam"])
        own_sample, own_src = compare_own(clean, noisy, rec, valid, e, prepared["photflam"], prepared["photplam"])
        sample_id = pair_id * 1000 + k
        ids = {"sample_id": sample_id, "crop_id": sample_id, "image_id": pair_id,
               "ratio": float(2.0 ** np.round(np.log2(ratio_noise)))}
        samples.append({**ids, "ratio_noise": ratio_noise, "ratio_exposure": ratio_exposure, "sigma": sigma_deep,
                        "sky_fraction": sky_fraction, "crowded": crowded, "threshold": threshold, "pair": pair_id,
                        "y": y, "x": x, **sample, **own_sample})
        sources.append(src.assign(**ids))
        own.append(own_src.assign(**ids))
        kept.append((sample["n_true"], {"noisy": noisy.astype(np.float32), "rec": rec.astype(np.float32),
                                        "clean": clean.astype(np.float32), "ratio": ids["ratio"], "crowded": crowded,
                                        "sample_id": sample_id}))
        kept = sorted(kept, key=lambda item: -item[0])[:keep_examples]
    return samples, sources, own, [example for _, example in kept]


# ------------------------------------------------------------------------------------ the run
def write_eval(out: Path, samples: list, sources: list, own: list, examples: list, cfg: Config, info: dict) -> dict:
    """One evaluation folder (as the evaluate stage writes it) and its figures."""
    from astrounets.evaluate.metrics import summary
    from astrounets.evaluate.run import EVAL_VERSION
    from astrounets.plots import plot_eval

    samples_df, sources_df = pd.DataFrame(samples), pd.concat(sources, ignore_index=True)
    own_df = pd.concat(own, ignore_index=True)
    write_parquet(samples_df, out / "samples.parquet")
    write_parquet(sources_df, out / "sources.parquet")
    write_parquet(own_df, out / "sources_own.parquet")
    examples = examples[:cfg.eval.n_examples]
    with atomic(out / "examples.npz") as tmp:
        np.savez_compressed(tmp, **{k: np.stack([x[k] for x in examples]) for k in ("noisy", "rec", "clean")},
                            **{k: np.asarray([x[k] for x in examples]) for k in ("ratio", "crowded", "sample_id")})
    result = summary(samples_df, sources_df, cfg.eval.mag_bins, own_df)
    result.update({**info, "eval_version": EVAL_VERSION})
    write_json(out / "summary.json", result)
    plot_eval(out, cfg.plots.dpi, detailed=cfg.plots.hexbins)
    return result


def run_realtest(cfg: Config, model_folder: str | Path | None = None, max_pairs: int | None = None,
                 pairs: pd.DataFrame | None = None) -> Path:
    from astrounets.infer import TrainedModel, resolve_model
    from astrounets.plots import pair_figure

    if model_folder is None:
        folder = resolve_model(cfg)
    elif str(model_folder).strip().lower() == "best":
        from astrounets.workflow import final_model

        folder = final_model(cfg)
    else:
        folder = cfg.path(str(model_folder))
    model = TrainedModel.load(folder)
    out = realtest_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(cfg) if pairs is None else pairs
    if max_pairs:
        pairs = pairs.head(max_pairs)
    if pairs.empty:
        raise RuntimeError(f"no image pairs in split '{cfg.realtest.split}' with exposure ratio >= {cfg.realtest.min_ratio}")
    results = {name: {"samples": [], "sources": [], "own": [], "examples": []} for name in INPUTS}
    done = []
    per_pair = max(1, int(np.ceil(cfg.eval.n_examples / len(pairs))))
    for pair_id, row in pairs.iterrows():
        missing = [p for p in (row["shallow_path"], row["deep_path"]) if not (cfg.mast_dir / p).exists()]
        if missing:
            done.append({**row.to_dict(), "pair": pair_id, "status": "missing file", "crops": 0})
            log.warning("realtest pair %d: %s not found", pair_id, ", ".join(missing))
            continue
        prepared = prepare_pair(cfg, model, row.to_dict(), seed=cfg.seed + int(pair_id))
        if prepared is None:
            done.append({**row.to_dict(), "pair": pair_id, "status": "no overlap", "crops": 0})
            continue
        measured = {name: measure_pair(cfg, prepared, pair_id, *keys, per_pair) for name, keys in INPUTS.items()}
        n = len(measured["real"][0])
        status = "ok" if n >= cfg.realtest.min_crops else "too few crops"
        meta = {k: prepared[k] for k in ("dy", "dx", "n_align", "align_rms", "sky_offset", "sigma_deep",
                                         "sigma_deep_native", "sigma_shallow",
                                         "ratio_noise", "sigma_rec", "sigma_rec_sim", "sigma_rec_sim_corr", "corr_x_shallow",
                                         "corr_y_shallow", "corr_x_deep", "corr_y_deep")}
        done.append({**row.to_dict(), "pair": pair_id, "status": status, "crops": n, **meta})
        log.info("realtest pair %d %s / %s: %d crops, offset (%.2f, %.2f) px from %d sources, noise ratio %.0f "
                 "(exposure %.0f), sky noise shallow %.4f -> %.4f, white control -> %.4f, correlated control (%.2f, %.2f) "
                 "-> %.4f, deep %.4f; %s", pair_id, row["shallow"], row["deep"], n, meta["dy"], meta["dx"],
                 meta["n_align"], meta["ratio_noise"], row["ratio_exposure"], meta["sigma_shallow"], meta["sigma_rec"],
                 meta["sigma_rec_sim"], meta["corr_x_shallow"], meta["corr_y_shallow"], meta["sigma_rec_sim_corr"],
                 meta["sigma_deep"], status)
        if status != "ok":
            continue
        for name, (s, src, o, ex) in measured.items():
            r = results[name]
            r["samples"] += s
            r["sources"] += src
            r["own"] += o
            r["examples"] += ex
        if pair_id < cfg.realtest.figures:
            pair_figure(out / "pairs" / f"{row['shallow']}_{row['deep']}.png", prepared,
                        f"{row['target']}: {row['shallow']} ({row['t_shallow']:.0f} s) against {row['deep']} "
                        f"({row['t_deep']:.0f} s); exposure ratio {row['ratio_exposure']:.1f}, noise ratio "
                        f"{meta['ratio_noise']:.0f}", measured["real"][0], cfg.plots.dpi)
        del prepared, measured
    table = pd.DataFrame(done)
    write_csv(table, out / "pairs.csv")
    if not results["real"]["samples"]:
        raise RuntimeError("no pair had enough crops where both images have data")
    info = {"run": folder.name, "model": str(folder), "pairs": int((table["status"] == "ok").sum()),
            "pairs_tried": len(table)}
    summaries = {name: write_eval(out / name, **r, cfg=cfg, info={**info, "input": name}) for name, r in results.items()}
    write_json(out / "summary.json", {**info, **summaries})
    for name, result in summaries.items():
        for group, o in result["groups"].items():
            log.info("realtest %s, %s crops (%d): forced flux scatter %.3f (noisy %.3f), PSNR %.1f (noisy %.1f), "
                     "completeness %.3f (noisy %.3f)", name, group, o["n_samples"], o["forced_flux_scatter_rec"],
                     o["forced_flux_scatter_noisy"], o["psnr_rec"], o["psnr_noisy"], o["completeness_rec"],
                     o["completeness_noisy"])
    return out / "summary.json"
