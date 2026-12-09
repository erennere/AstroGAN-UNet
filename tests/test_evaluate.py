import json

import keras
import numpy as np
import pandas as pd
import pytest

from astrounets.config import replace
from astrounets.data.dataset import load_crops
from astrounets.data.mock import make_image
from astrounets.data.noise import add_noise, noisy_sigma
from astrounets.data.pairs import eval_table
from astrounets.evaluate.detect import measure
from astrounets.evaluate.match import match
from astrounets.evaluate.metrics import compare, summary


def test_matching_is_one_to_one():
    truth = np.array([[10.0, 10.0], [11.0, 10.0], [50.0, 50.0]])
    found = np.array([[10.4, 10.0], [80.0, 80.0]])
    i_true, i_found = match(truth, found, radius=3.0)
    assert list(zip(i_true, i_found)) == [(0, 0)]  # two true sources near one detection: one match only
    assert match(truth, np.empty((0, 2)), 3.0)[0].size == 0


def test_detection_recovers_injected_sources(cfg):
    rng = np.random.default_rng(4)
    image, sigma, catalog = make_image(rng, 256, 5000.0, n_sources=10, border=False)
    found = measure(image, 3 * sigma, cfg.eval)
    i_true, i_found = match(catalog[["x", "y"]].to_numpy(), found[["x", "y"]].to_numpy(), 2.0)
    bright = catalog["flux"] > 1.0
    assert bright[i_true].sum() == bright.sum()
    ratio = found["flux"].to_numpy()[i_found] / catalog["flux"].to_numpy()[i_true]
    assert np.median(ratio[bright.to_numpy()[i_true]]) == pytest.approx(1.0, abs=0.1)  # Kron flux ~ total flux


def test_degenerate_sep_shapes_do_not_break_photometry(cfg, monkeypatch):
    """Real data gave theta = float32(pi/2), just above SEP's float64 limit, and SEP can return NaN or
    zero axes; such sources are measured with a circular aperture instead of crashing the evaluation."""
    import sep

    import astrounets.evaluate.detect as detect

    rng = np.random.default_rng(4)
    image, sigma, catalog = make_image(rng, 128, 5000.0, n_sources=6, border=False)
    real = sep.extract
    edge = np.float32(np.pi / 2)

    def odd_extract(*args, **kwargs):
        objects = real(*args, **kwargs).copy()
        objects["theta"][0], objects["theta"][1] = edge, -edge
        objects["a"][2], objects["b"][3] = np.nan, 0.0
        objects["x"][4] = np.nan
        return objects

    monkeypatch.setattr(detect.sep, "extract", odd_extract)
    found = measure(image, 3 * sigma, cfg.eval)
    assert len(found) >= 4 and found["x"].notna().all() and np.isfinite(found["flux"]).all()
    assert found["ellipticity"].isna().sum() == 2  # the NaN-axis and zero-axis sources have no shape


def test_shared_background_removes_the_flux_bias_of_noisy_images(cfg):
    """In a crowded field (like PHAT M31 in the pilot) a background estimated on the noisy image takes in
    more of the sources' light than one estimated on the deep image, so noisy-input fluxes came out
    ~0.2-0.3 mag too faint. With one background (from the deep image) for every image the bias is gone."""
    e = cfg.eval
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:128, 0:128]
    clean = rng.normal(0.0, 0.05, (128, 128))
    for _ in range(400):
        x0, y0 = rng.uniform(0, 128, 2)
        clean += np.exp(rng.uniform(np.log(0.5), np.log(20))) * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / 2.88) / 9.05
    noisy = add_noise(clean, 0.05, 16.0, rng)
    threshold = e.detect_nsigma * noisy_sigma(0.05, 16.0)

    def dmag(true, found):
        i_true, i_found = match(true[["x", "y"]].to_numpy(), found[["x", "y"]].to_numpy(), e.match_radius)
        return float(-2.5 * np.log10(np.nanmedian(found["flux"].to_numpy()[i_found] / true["flux"].to_numpy()[i_true])))

    own = dmag(measure(clean, threshold, e), measure(noisy, threshold, e))
    _, sources = compare(clean, noisy, clean, threshold, e, 1.9e-20, 15370.0)
    matched = sources[sources["matched_noisy"]]
    shared = float(-2.5 * np.log10(np.nanmedian(matched["flux_noisy"] / matched["flux_true"])))
    assert own > 0.1 and abs(shared) < 0.05


def test_perfect_reconstruction_scores_perfectly(cfg, monkeypatch):
    monkeypatch.setattr("astrounets.evaluate.metrics.MIN_SOURCES", 1)  # a single small image
    rng = np.random.default_rng(6)
    clean, sigma, _ = make_image(rng, 128, 2500.0, n_sources=8, border=False)
    noisy = add_noise(clean, sigma, 16.0, rng)
    threshold = cfg.eval.detect_nsigma * noisy_sigma(sigma, 16.0)
    sample, sources = compare(clean, noisy, clean.copy(), threshold, cfg.eval, 1.9275602e-20, 15369.176)
    samples = pd.DataFrame([{**sample, "sample_id": 0, "ratio": 16.0}])
    sources["sample_id"] = 0
    result = summary(samples, sources, cfg.eval.mag_bins)
    o = result["overall"]
    assert o["completeness_rec"] == 1.0 and o["purity_rec"] == 1.0
    assert o["flux_bias_rec"] == 0.0 and o["flux_scatter_rec"] == 0.0 and o["ssim_rec"] == pytest.approx(1.0)
    assert result["ranking"]["guard_ok_overall"] is True and set(result["groups"]) == {"overall", "sparse"}
    # returning the noisy input unchanged scores exactly like the noisy input
    sample2, sources2 = compare(clean, noisy, noisy.copy(), threshold, cfg.eval, 1.9275602e-20, 15369.176)
    assert sample2["tp_rec"] == sample2["tp_noisy"] and sample2["ssim_rec"] == sample2["ssim_noisy"]


def test_eval_set_is_frozen_and_identical_for_every_model(mock_data):
    crops = load_crops(mock_data)
    a = eval_table(crops, mock_data, "test", mock_data.dataset_dir())
    b = eval_table(crops, mock_data, "test", mock_data.dataset_dir())
    pd.testing.assert_frame_equal(a, b)
    assert set(a["split"]) == {"test"}
    assert (a["ratio"] <= np.minimum(mock_data.noise.ratio_max, a["exptime"] / mock_data.noise.min_new_exposure)).all()
    changed = replace(mock_data, {"eval": {"n_crops": 3}})
    chosen = eval_table(crops, changed, "test", mock_data.dataset_dir()).drop_duplicates("crop_id")
    assert chosen.groupby("crowded").size().to_dict() == {False: 3, True: 3}  # n_crops from each group


def _fake_run(cfg, model):
    """A run folder holding a hand-made 'best' generator."""
    from astrounets.config import save_config

    run = cfg.run_dir
    (run / "checkpoints").mkdir(parents=True, exist_ok=True)
    save_config(cfg, run / "config.yaml")
    model.save(run / "checkpoints" / "best.keras")
    (run / "checkpoints" / "best.json").write_text(json.dumps({"epoch": 1, "val_rec_loss": 0.0}))
    return run


def test_evaluate_identity_model_equals_noisy_input(mock_data):
    from astrounets.evaluate.run import evaluate

    ps = mock_data.dataset.patch_size
    inp = keras.Input((ps, ps, 1))
    identity = keras.Model(inp, keras.layers.Activation("linear")(inp))
    run = _fake_run(mock_data, identity)
    out = evaluate(mock_data, run, "mock", "test")
    result = json.loads((out / "summary.json").read_text())
    assert set(result["groups"]) == {"overall", "sparse", "crowded"}  # the mock test split has both
    for o in result["groups"].values():
        assert o["completeness_rec"] == pytest.approx(o["completeness_noisy"])
        assert o["flux_scatter_rec"] == pytest.approx(o["flux_scatter_noisy"], abs=1e-6)
        assert o["ssim_rec"] == pytest.approx(o["ssim_noisy"], abs=1e-6)
    groups = result["groups"]
    assert groups["sparse"]["n_samples"] + groups["crowded"]["n_samples"] == groups["overall"]["n_samples"]
    samples = pd.read_parquet(out / "samples.parquet")
    assert samples["crowded"].sum() == groups["crowded"]["n_samples"]
    samples = pd.read_parquet(out / "samples.parquet")
    assert len(samples) == len(eval_table(load_crops(mock_data), mock_data, "test", mock_data.dataset_dir()))
    assert {"dmag_rec", "matched_noisy", "mag_true"} <= set(pd.read_parquet(out / "sources.parquet").columns)
    own = pd.read_parquet(out / "sources_own.parquet")   # each image at its own noise: identical for the identity
    assert len(own) and (own["matched_rec"] == own["matched_noisy"]).all()
    for o in result["groups"].values():
        assert o["completeness_own_rec"] == o["completeness_own_noisy"] and o["purity_own_rec"] == o["purity_own_noisy"]
        assert o["sigma_ratio_own_rec"] == pytest.approx(1.0)
        # the identity reaches the noisy input's purity at the standard threshold, with the same completeness
        assert o["eqpur_index"] == 0 and o["completeness_eqpur_rec"] == o["completeness_own_noisy"]


def test_psnr_is_the_median_over_crops():
    from astrounets.evaluate.metrics import summarise

    samples = pd.DataFrame({"n_true": [1, 1, 1], "range": [1.0, 1.0, 100.0], "ratio": 2.0,
                            "tp_rec": 1, "n_rec": 1, "mse_rec": [0.01, 0.01, 1e6], "ssim_rec": 0.9,
                            "tp_noisy": 1, "n_noisy": 1, "mse_noisy": 0.01, "ssim_noisy": 0.9})
    cols = ["dmag_rec", "dmag_noisy", "matched_rec", "matched_noisy", "radius_rec", "radius_noisy",
            "radius_true", "ellipticity_rec", "ellipticity_noisy", "ellipticity_true"]
    out = summarise(samples, pd.DataFrame({c: pd.Series(dtype=float) for c in cols}))
    assert out["psnr_rec"] == pytest.approx(20.0)  # one wild crop (PSNR -20 dB) does not drag it down


def test_forced_photometry_measures_every_deep_source_in_its_own_aperture(cfg, monkeypatch):
    """Forced photometry: on the deep image it reproduces the catalogue exactly; a perfect reconstruction
    has no error; a reconstruction that dims every pixel by 10 % is 0.114 mag too faint for every source,
    whatever detection would have made of it."""
    from astrounets.evaluate.detect import background, forced

    monkeypatch.setattr("astrounets.evaluate.metrics.MIN_SOURCES", 1)  # a single small image
    rng = np.random.default_rng(11)
    clean, sigma, _ = make_image(rng, 128, 2000.0, n_sources=12, border=False)
    noisy = add_noise(clean, sigma, 8.0, rng)
    e, threshold = cfg.eval, cfg.eval.detect_nsigma * noisy_sigma(sigma, 8.0)
    back = background(clean, e)
    true = measure(clean, threshold, e, back)
    flux, radius = forced(clean, back, true, e)
    np.testing.assert_allclose(flux, true["flux"])
    np.testing.assert_allclose(radius, true["radius"])
    _, perfect = compare(clean, noisy, clean.copy(), threshold, e, 1.9e-20, 15369.0)
    assert np.allclose(perfect["dmag_forced_rec"], 0) and perfect["matched_rec"].all()
    dimmed = back + 0.9 * (clean - back)
    _, src = compare(clean, noisy, dimmed.astype(np.float32), threshold, e, 1.9e-20, 15369.0)
    assert len(src) == len(true) and np.isfinite(src["dmag_forced_noisy"]).mean() > 0.9
    np.testing.assert_allclose(src["dmag_forced_rec"], -2.5 * np.log10(0.9), atol=1e-4)
    samples = pd.DataFrame([{"sample_id": 0, "crowded": False, "ratio": 8.0, "n_true": len(true), "range": 1.0,
                             "n_rec": 1, "tp_rec": 1, "mse_rec": 1.0, "ssim_rec": 1.0,
                             "n_noisy": 1, "tp_noisy": 1, "mse_noisy": 1.0, "ssim_noisy": 1.0}])
    result = summary(samples, src.assign(sample_id=0), [20, 30])
    sparse = result["groups"]["sparse"]
    assert sparse["forced_flux_bias_rec"] == pytest.approx(0.114, abs=1e-3) and sparse["forced_flux_scatter_rec"] < 1e-3
    assert result["ranking"]["beats_noisy_sparse"] and result["ranking"]["forced_flux_bias_sparse"] == pytest.approx(0.114, abs=1e-3)


def test_a_run_trained_before_the_new_options_is_evaluated_again_with_forced_photometry(mock_data):
    import yaml

    from astrounets.evaluate.run import EVAL_VERSION, eval_dir, evaluate, is_current

    ps = mock_data.dataset.patch_size
    inp = keras.Input((ps, ps, 1))
    run = _fake_run(mock_data, keras.Model(inp, keras.layers.Activation("linear")(inp)))
    saved = yaml.safe_load((run / "config.yaml").read_text())   # as written before these options existed
    del saved["model"]["residual"], saved["train"]["select_by"], saved["train"]["flux_weight"]
    (run / "config.yaml").write_text(yaml.safe_dump(saved))
    eval_dir(run, "mock", "test").mkdir(parents=True, exist_ok=True)
    (eval_dir(run, "mock", "test") / "summary.json").write_text(json.dumps({"groups": {}}))
    assert not is_current(run, "mock", "test")
    out = evaluate(mock_data, run, "mock", "test")
    assert is_current(run, "mock", "test") and json.loads((out / "summary.json").read_text())["eval_version"] == EVAL_VERSION
    groups = json.loads((out / "summary.json").read_text())["groups"]
    for o in groups.values():   # the identity model measures exactly like the noisy input, forced or not
        assert o["forced_flux_scatter_rec"] == pytest.approx(o["forced_flux_scatter_noisy"], abs=1e-9)
        assert o["forced_radius_error_rec"] == pytest.approx(o["forced_radius_error_noisy"], abs=1e-9)


def test_flux_bias_and_scatter_need_enough_sources():
    from astrounets.evaluate.metrics import MIN_SOURCES, _robust

    assert all(np.isnan(_robust(np.array([0.3]))))   # one source would have scatter 0, the best possible
    values = np.r_[np.linspace(-0.1, 0.1, MIN_SOURCES - 1), np.nan, np.inf]
    assert all(np.isnan(_robust(values)))
    bias, scatter = _robust(np.r_[values, 0.0])
    assert bias == pytest.approx(0.0, abs=1e-12) and 0 < scatter < 0.2


def test_sky_sigma_measures_the_noise_around_sources_and_ignores_no_data(cfg):
    from astrounets.evaluate.detect import background, sky_sigma

    rng = np.random.default_rng(3)
    clean, _, _ = make_image(rng, 160, 2500.0, n_sources=10, border=False)
    noisy = clean + rng.normal(0, 0.02, clean.shape)
    valid = np.ones(clean.shape, bool)
    noisy[:40, :40], valid[:40, :40] = np.median(noisy), False   # a flat no-data patch, as the evaluation fills it
    sigma = sky_sigma(noisy, background(noisy, cfg.eval), valid)
    deep = sky_sigma(clean, background(clean, cfg.eval))
    assert np.sqrt(deep ** 2 + 0.02 ** 2) == pytest.approx(sigma, rel=0.08)


def test_each_image_searched_at_its_own_noise(cfg):
    """compare_own: a perfect reconstruction finds every deep-image source at the deep image's own noise
    and nothing else; returning the noisy input scores exactly like the noisy input; a smoothed noisy
    image has lower noise of its own, so it is searched deeper."""
    from scipy.ndimage import gaussian_filter

    from astrounets.evaluate.metrics import compare_own

    rng = np.random.default_rng(5)
    clean, sigma, _ = make_image(rng, 160, 2500.0, n_sources=12, border=False)
    noisy = add_noise(clean, sigma, 16.0, rng)
    valid = np.ones(clean.shape, bool)
    perfect, src = compare_own(clean, noisy, clean.copy(), valid, cfg.eval, 1.9e-20, 15369.0)
    assert perfect["n_true_own"] == len(src) > 0 and perfect["tp_own_rec"] == perfect["n_own_rec"] == perfect["n_true_own"]
    assert perfect["sigma_own_noisy"] > 2 * perfect["sigma_own_deep"] and src["matched_rec"].all()
    same, _ = compare_own(clean, noisy, noisy.copy(), valid, cfg.eval, 1.9e-20, 15369.0)
    assert same["tp_own_rec"] == same["tp_own_noisy"] and same["n_own_rec"] == same["n_own_noisy"]
    smooth, smooth_src = compare_own(clean, noisy, gaussian_filter(noisy, 1.0), valid, cfg.eval, 1.9e-20, 15369.0)
    assert smooth["sigma_own_rec"] < 0.6 * smooth["sigma_own_noisy"]
    # higher thresholds find fewer sources, never more; the first rung is the standard threshold
    found = [smooth[f"n_own_rec_t{i}"] for i in range(9)]
    assert found == sorted(found, reverse=True) and smooth["n_own_rec_t0"] == smooth["n_own_rec"]
    assert (smooth_src["matched_rec_t0"] == smooth_src["matched_rec"]).all()


def test_equal_purity_takes_the_lowest_threshold_that_reaches_the_noisy_purity():
    from astrounets.evaluate.metrics import OWN_LADDER, equal_purity

    row = {"n_true_own": 100, "n_own_noisy": 60, "tp_own_noisy": 57, "nsigma_own": 2.25}   # noisy purity 0.95
    purity = [0.60, 0.80, 0.90, 0.96, 0.98, 0.99, 1.0, 1.0, 1.0]
    found = [150, 110, 100, 90, 80, 70, 60, 50, 40]
    for i in range(len(OWN_LADDER)):
        row[f"n_own_rec_t{i}"], row[f"tp_own_rec_t{i}"] = found[i], round(found[i] * purity[i])
    eq = equal_purity(pd.DataFrame([row]))
    assert eq["eqpur_index"] == 3 and eq["eqpur_nsigma_rec"] == pytest.approx(OWN_LADDER[3] * 2.25)
    assert eq["completeness_eqpur_rec"] == pytest.approx(round(90 * 0.96) / 100) and eq["purity_eqpur_rec"] >= 0.95
    row.update({f"tp_own_rec_t{i}": 0 for i in range(len(OWN_LADDER))})
    assert equal_purity(pd.DataFrame([row]))["eqpur_index"] == -1   # never reaches it: no number
