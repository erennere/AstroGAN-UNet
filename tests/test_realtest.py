"""astrounets realtest: pairs of real images, resampling and alignment, the run on a mock pair."""
import json

import numpy as np
import pandas as pd
import pytest
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift

from astrounets.data.fits_io import write_image
from astrounets.data.mock import make_image
from astrounets.evaluate.detect import background, sky_sigma
from astrounets.realtest import align, correlated_noise, correlation, find_pairs, realtest_dir, resample, run_realtest
from conftest import smoke_config
from test_infer import WCS_HEADER, _identity, _model_folder

SIZE = 256


def _sky(seed=0):
    """A noise-free mock sky (e-/s) with enough bright sources to align on."""
    image, _, _ = make_image(np.random.default_rng(seed), SIZE, 1e12, n_sources=80, border=False)
    return image


def _header(**changes):
    return {**WCS_HEADER, "CRPIX1": SIZE / 2, "CRPIX2": SIZE / 2, "EXPTIME": 1000.0, "FILTER": "F160W",
            "BUNIT": "ELECTRONS/S", **changes}


def test_resample_onto_the_same_grid_is_the_image_and_a_shift_moves_it():
    image = _sky()
    w = WCS(_header())
    np.testing.assert_allclose(resample(image, w, w, image.shape), image, rtol=1e-5, atol=1e-6)
    moved = resample(image, w, w, image.shape, (3.0, -2.0))
    np.testing.assert_allclose(moved[10:-10, 10:-10], image[7:-13, 12:-8], rtol=1e-5, atol=1e-6)
    assert np.isnan(moved[:3]).all() and np.isfinite(moved[3:, :-2]).all()  # outside the source image: no data


def test_resample_follows_the_wcs_and_keeps_no_data_out():
    image = _sky()
    image[100:110, 100:110] = np.nan
    src, dst = WCS(_header()), WCS(_header(CRPIX1=SIZE / 2 + 5, CRPIX2=SIZE / 2 - 7))  # dst pixel = src pixel + (5, -7)
    out = resample(image, src, dst, image.shape)
    np.testing.assert_allclose(out[20:200, 20:90], image[27:207, 15:85], rtol=1e-5, atol=1e-6)
    assert np.isnan(out[93:103, 105:115]).all(), "no-data pixels stay no data where they land"


def test_align_recovers_an_offset_between_the_two_images():
    sky = _sky(1)
    rng = np.random.default_rng(2)
    deep = sky + rng.normal(0, 0.01, sky.shape)
    shallow = nd_shift(sky, (1.6, -2.3), order=3, mode="nearest") + rng.normal(0, 0.04, sky.shape)
    cfg = smoke_config_for_eval()
    found = align(shallow, deep, np.ones(sky.shape, bool), 10.0, cfg.eval)
    assert found["n_align"] >= 10
    assert abs(found["dy"] - 1.6) < 0.15 and abs(found["dx"] + 2.3) < 0.15


def smoke_config_for_eval():
    from conftest import SMOKE
    from astrounets.config import load_config

    return load_config(SMOKE)


def test_correlation_of_white_and_smoothed_noise():
    rng = np.random.default_rng(0)
    white = rng.normal(0, 1, (300, 300))
    use = np.ones(white.shape, bool)
    assert max(abs(c) for c in correlation(white, use)) < 0.02
    smoothed = white + np.roll(white, 1, axis=1)  # neighbours along x share half their noise
    cx, cy = correlation(smoothed, use)
    assert abs(cx - 0.5) < 0.03 and abs(cy) < 0.02


@pytest.mark.parametrize("cx, cy", [(0.0, 0.0), (0.3, 0.05), (0.5, 0.45)])
def test_correlated_noise_has_unit_spread_and_the_asked_correlation(cx, cy):
    noise = correlated_noise(np.random.default_rng(1), (400, 400), cx, cy)
    assert abs(noise.std() - 1) < 0.02
    got = correlation(noise, np.ones(noise.shape, bool))
    assert abs(got[0] - cx) < 0.02 and abs(got[1] - cy) < 0.02


def _tables(cfg, rows):
    """metadata.parquet and the 'all' crop table for images given as (id, t, ra, dec, split, tile)."""
    meta = pd.DataFrame([{"id": i, "exposure": t, "ra": ra, "dec": dec, "aperture": "IR", "pi": "PI" + i[:4],
                          "target": "FIELD", "url": None, "path": None, "tile": tile, "split": split}
                         for i, t, ra, dec, split, tile in rows])
    crops = pd.DataFrame([{"crop_id": k, "image_id": i, "path": f"originals/{i.lower()}_drz.fits", "exptime": t,
                           "photflam": 1.9e-20, "photplam": 15370.0, "crowded": False, "split": split}
                          for k, (i, t, ra, dec, split, tile) in enumerate(rows)])
    cfg.mast_dir.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(cfg.mast_dir / "metadata.parquet")
    cfg.dataset_dir("all").mkdir(parents=True, exist_ok=True)
    crops.to_parquet(cfg.dataset_dir("all") / "crops.parquet")


def test_find_pairs_applies_the_rules(tmp_path):
    cfg = smoke_config(tmp_path, realtest={"max_per_deep": 1, "min_ratio": 3.0, "max_separation": 40.0})
    near = 10 / 3600
    _tables(cfg, [
        ("IAAA01010", 4000.0, 150.0, 2.0, "test", 1),          # deep
        ("IAAA01ABQ", 200.0, 150.0, 2.0, "test", 1),           # same visit as the deep image: never paired with it
        ("IBBB02ABQ", 200.0, 150.0 + near, 2.0, "test", 1),    # ratio 20
        ("IBBB03ABQ", 500.0, 150.0, 2.0 + near, "test", 1),    # ratio 8, but the deep image is taken (max_per_deep 1)
        ("ICCC01010", 2000.0, 150.0, 2.0 + near, "test", 1),   # another deep image: pairs with IBBB03ABQ (ratio 4)
        ("IDDD01ABQ", 1500.0, 150.0, 2.0, "test", 1),          # ratio 2.7 or less: too shallow a pair
        ("IEEE01ABQ", 100.0, 151.0, 2.0, "test", 2),           # nothing within 40"
        ("IFFF01ABQ", 100.0, 150.0, 2.0, "val", 1),            # another split
    ])
    pairs = find_pairs(cfg)
    got = list(zip(pairs["shallow"], pairs["deep"]))
    assert ("IBBB02ABQ", "IAAA01010") in got
    assert ("IAAA01ABQ", "IAAA01010") not in got
    assert all(d != "IAAA01010" for s, d in got if s != "IBBB02ABQ"), "max_per_deep"
    assert all("IEEE" not in s and "IFFF" not in s and "IDDD" not in s for s, _ in got)
    assert (pairs["ratio_exposure"] >= 3.0).all() and (pairs["separation"] <= 40.0).all()
    assert pairs["shallow"].is_unique
    assert pairs["ratio_exposure"].is_monotonic_decreasing


def test_realtest_on_a_mock_pair_writes_both_evaluations(tmp_path):
    cfg = smoke_config(tmp_path, realtest={"figures": 1, "min_crops": 2})
    sky = _sky(3)
    rng = np.random.default_rng(4)
    t_deep, t_shallow, sigma_deep = 4000.0, 250.0, 0.01
    deep = sky + rng.normal(0, sigma_deep, sky.shape)
    shallow = nd_shift(sky, (0.8, -1.2), order=3, mode="nearest") + rng.normal(0, sigma_deep * 4, sky.shape)
    ones = np.ones(sky.shape, np.float32)
    write_image(cfg.mast_dir / "originals" / "iaaa01010_drz.fits", deep, "SCI", _header(EXPTIME=t_deep), weight=ones * t_deep)
    write_image(cfg.mast_dir / "originals" / "ibbb02abq_drz.fits", shallow, "SCI", _header(EXPTIME=t_shallow),
                weight=ones * t_shallow)
    _tables(cfg, [("IAAA01010", t_deep, 53.1, -27.8, "test", 1), ("IBBB02ABQ", t_shallow, 53.1, -27.8, "test", 1)])
    folder = _model_folder(cfg, _identity())
    path = run_realtest(cfg, folder)
    out = realtest_dir(cfg)
    assert path == out / "summary.json"
    pairs = pd.read_csv(out / "pairs.csv")
    assert list(pairs["status"]) == ["ok"] and pairs.loc[0, "crops"] == 16
    assert abs(pairs.loc[0, "dy"] - 0.8) < 0.2 and abs(pairs.loc[0, "dx"] + 1.2) < 0.2
    assert 10 < pairs.loc[0, "ratio_noise"] < 25, "noise ratio 16"
    assert abs(pairs.loc[0, "ratio_exposure"] - 16) < 1e-6
    for name in ("real", "sim", "sim_corr"):
        assert {"samples.parquet", "sources.parquet", "sources_own.parquet", "examples.npz", "summary.json"} <= {
            p.name for p in (out / name).iterdir()}
        samples = pd.read_parquet(out / name / "samples.parquet")
        assert len(samples) == 16 and set(samples["ratio"]) <= {8.0, 16.0, 32.0}
        assert (samples["ratio_exposure"] - 16).abs().max() < 1e-3
        assert (samples["ssim_rec"] - samples["ssim_noisy"]).abs().max() < 1e-4, "identity model: rec = noisy"
        assert (out / name / "plots" / "examples.png").exists()
    summary = json.loads(path.read_text())
    assert summary["pairs"] == 1 and set(summary) >= {"real", "sim", "sim_corr", "model", "run"}
    assert summary["real"]["input"] == "real" and summary["real"]["eval_version"] >= 4
    assert (out / "pairs" / "IBBB02ABQ_IAAA01010.png").stat().st_size > 10_000


def test_the_sim_control_has_the_real_image_s_noise(tmp_path):
    """The control's pixel noise equals the real shallow image's (white noise added to the deep image)."""
    cfg = smoke_config(tmp_path)
    sky = _sky(5)
    rng = np.random.default_rng(6)
    deep = sky + rng.normal(0, 0.01, sky.shape)
    shallow = sky + rng.normal(0, 0.05, sky.shape)
    ones = np.ones(sky.shape, np.float32)
    write_image(cfg.mast_dir / "originals" / "iaaa01010_drz.fits", deep, "SCI", _header(), weight=ones * 2500)
    write_image(cfg.mast_dir / "originals" / "ibbb02abq_drz.fits", shallow, "SCI", _header(), weight=ones * 100)
    _tables(cfg, [("IAAA01010", 2500.0, 53.1, -27.8, "test", 1), ("IBBB02ABQ", 100.0, 53.1, -27.8, "test", 1)])
    from astrounets.infer import TrainedModel
    from astrounets.realtest import prepare_pair

    model = TrainedModel.load(_model_folder(cfg, _identity()))
    p = prepare_pair(cfg, model, find_pairs(cfg).iloc[0].to_dict(), seed=1)
    back = background(p["deep"].astype(float), cfg.eval)
    assert abs(sky_sigma(p["sim"], back, p["valid"]) / sky_sigma(p["shallow"], back, p["valid"]) - 1) < 0.05
    assert abs(p["ratio_noise"] - 25) < 4
    assert max(abs(p["corr_x_shallow"]), abs(p["corr_y_shallow"])) < 0.05, "white noise in the mock shallow image"


def test_pair_figure_zooms_on_the_measured_crops_even_at_the_image_edge():
    """The covered region can start a few pixels in; a crop at x = 0 must still be shown where it was measured."""
    from astrounets.plots import pair_boxes

    valid = np.zeros((600, 500), bool)
    valid[3:590, 2:500] = True
    samples = [{"y": 256, "x": 0, "n_true": 40}, {"y": 0, "x": 256, "n_true": 10}, {"y": 256, "x": 256, "n_true": 30}]
    region, boxes = pair_boxes(valid, samples, 256)
    assert region == (3, 590, 2, 500)
    assert boxes == [(256, 512, 0, 256), (256, 512, 256, 512)]
