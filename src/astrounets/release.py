"""`astrounets release`: the study's final model and report as files for a GitHub release.

release/<tag>/
  astrounets-<tag>-model.zip   the final model (workflow.final: final.json): best.keras, config.yaml,
                               best.json, train.json, history.csv, MODEL_CARD.md and test_results.csv.
                               Unzip it and give the folder to `astrounets denoise --model`.
  astrounets-<tag>-report.zip  the study report (figures, tables, index.txt) without the other models, the
                               final model's evaluation figures (final_model_figures/<test set>/) and, if
                               `astrounets realtest` was run on the final model, its results (realtest/)
  RELEASE_NOTES.md             the text for the release page (the model card plus the file list)
  SHA256SUMS                   checksums of the two zip files

Everything is taken from files the workflow and `astrounets realtest` wrote; nothing is trained or
evaluated here. The model card has a section on real short exposures when the real-data test was run on
the final model.
"""
from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import zipfile
from pathlib import Path

import pandas as pd
import yaml

from astrounets.config import Config
from astrounets.evaluate.metrics import OWN_LADDER
from astrounets.files import atomic, write_text
from astrounets.workflow import final_path, report_index, results_path

log = logging.getLogger(__name__)

MODEL_FILES = ("checkpoints/best.keras", "checkpoints/best.json", "config.yaml", "train.json", "history.csv")


def _commit(folder: Path) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=folder, capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _value(row, key: str) -> float:
    try:
        return float(row.get(key, float("nan")))
    except (TypeError, ValueError):
        return float("nan")


def _fmt(x: float, spec: str) -> str:
    return "–" if pd.isna(x) else format(x, spec)


def results_table(rows: pd.DataFrame) -> list[str]:
    """Markdown table of the final model on each test set, against the noisy input."""
    lines = ["| test set | flux error vs noisy input | PSNR gain [dB] | SSIM (noisy) | completeness (noisy) | "
             "purity (noisy) | completeness at own noise (noisy) | purity at own noise (noisy) | "
             "completeness at the noisy input's purity (noisy) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in rows.iterrows():
        flux = _value(r, "forced_flux_scatter_rec") / _value(r, "forced_flux_scatter_noisy")
        lines.append(
            f"| {r['test_on']} | {_fmt(flux, '.2f')}× ({_fmt(_value(r, 'forced_flux_scatter_rec'), '.3f')} vs "
            f"{_fmt(_value(r, 'forced_flux_scatter_noisy'), '.3f')} mag) | "
            f"{_fmt(_value(r, 'psnr_rec') - _value(r, 'psnr_noisy'), '+.1f')} | "
            f"{_fmt(_value(r, 'ssim_rec'), '.3f')} ({_fmt(_value(r, 'ssim_noisy'), '.3f')}) | "
            f"{_fmt(_value(r, 'completeness_rec'), '.3f')} ({_fmt(_value(r, 'completeness_noisy'), '.3f')}) | "
            f"{_fmt(_value(r, 'purity_rec'), '.3f')} ({_fmt(_value(r, 'purity_noisy'), '.3f')}) | "
            f"{_fmt(_value(r, 'completeness_own_rec'), '.3f')} ({_fmt(_value(r, 'completeness_own_noisy'), '.3f')}) | "
            f"{_fmt(_value(r, 'purity_own_rec'), '.3f')} ({_fmt(_value(r, 'purity_own_noisy'), '.3f')}) | "
            f"{_fmt(_value(r, 'completeness_eqpur_rec'), '.3f')} ({_fmt(_value(r, 'completeness_own_noisy'), '.3f')}"
            f"{', at ' + _fmt(_value(r, 'eqpur_nsigma_rec'), '.1f') + ' x its noise' if pd.notna(_value(r, 'eqpur_nsigma_rec')) else ''}) |")
    return lines


REALTEST_INPUTS = (("real", "real short exposure", "sigma_rec"),
                   ("sim", "deep image + white noise at the real noise level (the simulation)", "sigma_rec_sim"),
                   ("sim_corr", "deep image + noise as correlated as the real noise", "sigma_rec_sim_corr"))


def load_realtest(cfg: Config, final: dict) -> dict | None:
    """The real-data test (`astrounets realtest`) of the final model, or None if it was not run on it."""
    from astrounets.realtest import realtest_dir

    folder = realtest_dir(cfg)
    path = folder / "summary.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("run") != Path(final["run"]).name:
        log.warning("%s is the real-data test of %s, not of the final model %s: left out", path, summary.get("run"),
                    final["run"])
        return None
    pairs = pd.read_csv(folder / "pairs.csv") if (folder / "pairs.csv").exists() else pd.DataFrame()
    ok = pairs[pairs["status"] == "ok"] if "status" in pairs else pairs
    left = {name: float((ok[col] / ok["sigma_shallow"]).median()) if {col, "sigma_shallow"} <= set(ok) else float("nan")
            for name, _, col in REALTEST_INPUTS}
    return {"summary": summary, "left": left, "folder": folder, "targets": int(ok["target"].nunique()) if "target" in ok else 0}


def realtest_section(rt: dict) -> list[str]:
    """Markdown section: the final model on real short exposures against deep images of the same sky."""
    s = rt["summary"]
    real = s["real"]["overall"]
    lines = [
        "## On real short exposures", "",
        f"`astrounets realtest`: {s['pairs']} pairs of real test-split images of the same sky from different visits "
        f"({real['n_samples']} crops, {rt['targets']} targets), the deep one with at least 3x the exposure. The short "
        "exposure is denoised and compared with the deep image, crop by crop as above. The same deep image with "
        "white noise up to the real image's noise (the simulation the results above rest on), and with noise as "
        "correlated between neighbouring pixels as the real noise, go through the same steps.", "",
        "| input | noise left | flux error vs noisy input | PSNR gain [dB] | completeness at the noisy input's purity (noisy) |",
        "|---|---|---|---|---|"]
    for name, label, _ in REALTEST_INPUTS:
        o = s.get(name, {}).get("overall")
        if not o:
            continue
        flux = _value(o, "forced_flux_scatter_rec") / _value(o, "forced_flux_scatter_noisy")
        lines.append(
            f"| {label} | {_fmt(100 * rt['left'][name], '.0f')} % | {_fmt(flux, '.2f')}× "
            f"({_fmt(_value(o, 'forced_flux_scatter_rec'), '.3f')} vs {_fmt(_value(o, 'forced_flux_scatter_noisy'), '.3f')} mag) | "
            f"{_fmt(_value(o, 'psnr_rec') - _value(o, 'psnr_noisy'), '+.1f')} | "
            f"{_fmt(_value(o, 'completeness_eqpur_rec'), '.3f')} ({_fmt(_value(o, 'completeness_own_noisy'), '.3f')}) |")
    lines += ["", "Noise left: median over the pairs of the output's sky noise divided by the input's. Real images "
              "differ from the deep ones by more than their noise (PSF from visit to visit, detector artefacts, "
              "variable sources), so compare the model with the noisy input within a row, not across rows. Figures "
              "and tables: `realtest/` in the report zip.", ""]
    return lines


def _realtest_note(rt: dict | None) -> list[str]:
    """A limitation line from the real-data test."""
    if rt is None:
        return []
    o = rt["summary"]["real"]["overall"]
    left, white, corr = rt["left"]["real"], rt["left"]["sim"], rt["left"]["sim_corr"]
    flux = _value(o, "forced_flux_scatter_rec") / _value(o, "forced_flux_scatter_noisy")
    c_rec, c_noisy = _value(o, "completeness_eqpur_rec"), _value(o, "completeness_own_noisy")
    photometry = (f"does not improve photometry (flux error {_fmt(flux, '.2f')}x the input's)" if not flux < 0.98
                  else f"improves photometry (flux error {_fmt(flux, '.2f')}x the input's)")
    detection = (f"or detection at equal purity (completeness {_fmt(c_rec, '.3f')} vs {_fmt(c_noisy, '.3f')})"
                 if pd.isna(c_rec) or not c_rec > c_noisy + 0.01
                 else f"and finds more sources at equal purity (completeness {_fmt(c_rec, '.3f')} vs {_fmt(c_noisy, '.3f')})")
    line = (f"- **Real short exposures**: it removes {_fmt(100 * (1 - left), '.0f')} % of their pixel noise (white noise "
            f"at the same level: {_fmt(100 * (1 - white), '.0f')} %) and {photometry} {detection}; see *On real short "
            "exposures*.")
    if left - white > 0.1 and abs(corr - left) < 0.1:
        line += (f" Noise as correlated between neighbouring pixels as the real noise gives the same result "
                 f"({_fmt(100 * (1 - corr), '.0f')} % removed): the training noise is white, the noise of real drizzled "
                 "images is not, so the simulated results above overstate what it does on real data.")
    return [line]


def model_card(cfg: Config, tag: str, final: dict, run_cfg: dict, train: dict, rows: pd.DataFrame, commit: str,
               realtest: dict | None = None) -> str:
    m, s, t, n = run_cfg["model"], run_cfg["scaling"], run_cfg["train"], run_cfg["noise"]
    data = {}
    summary = cfg.dataset_dir(final["train_on"]) / "summary.json"
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
    flux_term = f" + {t.get('flux_weight', 0):g} x flux term (Gaussian-blurred residual, 1/2/4 px)" if t.get("flux_weight") else ""
    lines = [
        f"# astrounets {tag}: denoiser for HST WFC3/IR F160W images", "",
        f"Model `{final['run']}` from the study in `{Path(cfg.paths.runs).name}/`, "
        + (f"chosen by hand (workflow.final.run; the ranking on {final['selected_on']} preferred "
           f"`{final.get('ranking_best')}`)" if final.get("chosen_by") == "workflow.final.run"
           else f"the best by the ranking rule on {final['selected_on']}")
        + f". Repository commit {commit}.", "",
        "## What it is", "",
        f"- {'U-Net' if m['type'] == 'unet' else 'GAN (U-Net generator, conditional PatchGAN)'}, depth {m['depth']}, "
        f"{m['filters']} filters, {'attention gates, ' if m.get('attention') else ''}"
        f"{'residual output (the network adds a correction to its input)' if m.get('residual') else 'direct output'}; "
        f"{run_cfg['dataset']['patch_size']} px tiles.",
        f"- Each tile scaled on its own ({s['mode']}, fitted on the noisy input and inverted afterwards); "
        f"loss {t['loss']}{flux_term}.",
        f"- Trained on dataset `{final['train_on']}`"
        + (f": {data.get('images_used')} F160W drizzled images, {data.get('crops_per_split', {}).get('train')} training crops "
           f"of {data.get('patch_size')} px from sky tiles kept apart from the validation and test tiles" if data else "")
        + ". Shorter exposures are simulated by adding Gaussian noise: exposure ratios "
          f"{n['ratio_min']:g}–{n['ratio_max']:g}, at least {n['min_new_exposure']:g} s left.",
        f"- Learning rate {t['learning_rate']:g}, {train.get('epochs')} epochs; kept checkpoint: epoch "
        f"{train.get('best_epoch')}, chosen by {train.get('selected_by', 'validation loss')}"
        + (" (forced-photometry flux scatter of the validation sources)" if train.get("selected_by") == "flux" else "") + ".",
        "", "## Results on the test sets", "",
        "Test images were used neither in training nor in choosing the model. Each test crop is compared with "
        "the same crop as a simulated shorter exposure (the noisy input). Flux error: robust scatter of "
        "(measured − true) magnitude of every deep-image source measured in its own aperture, model divided by "
        "noisy input (below 1 = better than the noisy input). Completeness and purity: detection with the noisy "
        "input's threshold; \"at own noise\": each image searched at its own noise level against the deep "
        "image's sources at its own noise. \"At the noisy input's purity\": the output searched at the lowest of "
        f"several higher thresholds (up to {max(OWN_LADDER) * cfg.eval.detect_nsigma:g} x its noise) at which its "
        "detections are as reliable as the noisy input's; – where none is.", "",
        *results_table(rows), "",
        *(realtest_section(realtest) if realtest else []),
        "## Use", "",
        "```",
        f"astrounets denoise image_drz.fits --model astrounets-{tag}-model/ --out denoised/",
        "```", "",
        "Input: F160W drizzled images in e-/s (or electrons with EXPTIME), 0.128\"/pixel; other filters, "
        "instruments or pixel scales are processed with a warning. Output: a copy of the FITS file with the "
        "reconstruction in SCI and a comparison figure. No-data pixels keep their values.", "",
        "## Limitations", "",
        "- Trained on simulated shorter exposures: white Gaussian noise added to drizzled images. Real short "
        "exposures have spatially correlated noise, and the photon noise of the sources themselves is not simulated.",
        *_realtest_note(realtest),
        "- Photometry: see the flux error above; crowded fields (the `all` test set holds most crowded crops) "
        "lose more accuracy than deep extragalactic fields.",
        "- At the noisy input's detection threshold it finds slightly fewer of the faintest sources (completeness "
        "above).",
        *_detection_note(rows),
        "- Bad pixels and cosmic-ray residuals in the input are kept and stand out once the noise is removed.",
        "- F160W only.",
    ]
    return "\n".join(lines) + "\n"


def _detection_note(rows: pd.DataFrame) -> list[str]:
    """A limitation line when searching the output at its own pixel noise lets spurious sources through."""
    worst = None
    for _, r in rows.iterrows():
        drop = _value(r, "purity_own_noisy") - _value(r, "purity_own_rec")
        if pd.notna(drop) and drop > 0.02 and (worst is None or drop > worst[0]):
            worst = (drop, r)
    if worst is None:
        return []
    r = worst[1]
    line = (f"- Do not detect sources on the output with a threshold set by its pixel noise: its leftover errors are "
            f"smooth and correlated, so that noise looks {_fmt(_value(r, 'sigma_ratio_own_rec'), '.2f')}x the input's and "
            f"spurious blobs pass (purity {_fmt(_value(r, 'purity_own_rec'), '.2f')} vs "
            f"{_fmt(_value(r, 'purity_own_noisy'), '.2f')} on {r['test_on']}).")
    if pd.notna(_value(r, "eqpur_nsigma_rec")):
        line += (f" At {_fmt(_value(r, 'eqpur_nsigma_rec'), '.1f')} x its pixel noise it reaches the noisy input's purity, "
                 f"with completeness {_fmt(_value(r, 'completeness_eqpur_rec'), '.3f')} vs "
                 f"{_fmt(_value(r, 'completeness_own_noisy'), '.3f')}.")
    return [line]


def _zip(path: Path, members: list[tuple[Path, str]]) -> Path:
    with atomic(path) as tmp:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for src, name in members:
                z.write(src, name)
    return path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_release(cfg: Config, tag: str, out: str | Path | None = None) -> Path:
    if not final_path(cfg).exists():
        raise FileNotFoundError(f"{final_path(cfg)} not found: the study has no final model yet")
    if not report_index(cfg).exists():
        raise FileNotFoundError(f"{report_index(cfg)} not found: run `astrounets report` first")
    final = json.loads(final_path(cfg).read_text(encoding="utf-8"))
    run_dir = cfg.runs_dir / final["run"]
    if not (run_dir / "checkpoints" / "best.keras").exists():
        raise FileNotFoundError(f"{run_dir} holds no trained model")
    out = Path(out) if out else Path("release") / tag
    out.mkdir(parents=True, exist_ok=True)
    run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    train = json.loads((run_dir / "train.json").read_text(encoding="utf-8")) if (run_dir / "train.json").exists() else {}
    results = pd.read_csv(results_path(cfg)) if results_path(cfg).exists() else pd.DataFrame(columns=["run", "test_on"])
    rows = results[results["run"] == final["run"]]
    commit = _commit(Path.cwd())
    realtest = load_realtest(cfg, final)
    card = model_card(cfg, tag, final, run_cfg, train, rows, commit, realtest)

    name = f"astrounets-{tag}-model"
    write_text(out / "MODEL_CARD.md", card)
    with atomic(out / "test_results.csv") as tmp:
        rows.to_csv(tmp, index=False)
    members = [(run_dir / f, f"{name}/{Path(f).name}") for f in MODEL_FILES if (run_dir / f).exists()]
    members += [(out / "MODEL_CARD.md", f"{name}/MODEL_CARD.md"), (out / "test_results.csv", f"{name}/test_results.csv")]
    model_zip = _zip(out / f"{name}.zip", members)

    report = report_index(cfg).parent
    rname = f"astrounets-{tag}-report"
    members = [(p, f"{rname}/{p.relative_to(report).as_posix()}") for p in sorted(report.rglob("*"))
               if p.is_file() and "models" not in p.relative_to(report).parts]
    for plots in sorted((run_dir / "eval").glob("*/plots")):
        members += [(p, f"{rname}/final_model_figures/{plots.parent.name}/{p.relative_to(plots).as_posix()}")
                    for p in sorted(plots.rglob("*.png"))]
    if realtest:
        rt = realtest["folder"]
        members += [(p, f"{rname}/realtest/{p.relative_to(rt).as_posix()}") for p in sorted(rt.rglob("*"))
                    if p.is_file() and (p.suffix == ".png" or p.name in ("summary.json", "pairs.csv"))]
    report_zip = _zip(out / f"{rname}.zip", members)

    sums = "".join(f"{_sha256(p)}  {p.name}\n" for p in (model_zip, report_zip))
    write_text(out / "SHA256SUMS", sums)
    notes = card + "\n## Files\n\n" + "\n".join([
        f"- `{model_zip.name}`: the model ({model_zip.stat().st_size / 1e6:.0f} MB); unzip and pass the folder to "
        "`astrounets denoise --model`.",
        f"- `{report_zip.name}`: the study report (ranking, tuning, results figures and tables), the evaluation "
        "figures of this model" + (" and its real-data test (`realtest/`)." if realtest else "."),
        "- `SHA256SUMS`: checksums."]) + "\n"
    write_text(out / "RELEASE_NOTES.md", notes)
    log.info("release %s written to %s", tag, out)
    return out
