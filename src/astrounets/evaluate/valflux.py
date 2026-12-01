"""Photometry check of the fixed validation set, for choosing a run's best epoch (train.select_by: flux).

The deep-image sources of every validation crop are found once, as the evaluation finds them (absolute
threshold eval.detect_nsigma x the crop's noisy-input sigma, background from the deep image). After an
epoch, each source is measured in its own aperture in the reconstruction (forced photometry), and the
robust scatter of Δmag is taken per crop group and averaged with the ranking.groups weights.
"""
from __future__ import annotations

import numpy as np

from astrounets.config import Eval
from astrounets.evaluate.detect import background, forced, measure
from astrounets.evaluate.metrics import MIN_SOURCES


class ValidationPhotometry:
    def __init__(self, clean: np.ndarray, threshold: np.ndarray, crowded: np.ndarray, e: Eval, groups: dict[str, float]):
        self.e, self.groups, self.crowded = e, groups, np.asarray(crowded, bool)
        self.items = []
        for image, thr in zip(clean, threshold):
            back = background(image, e)
            catalogue = measure(image, float(thr), e, back) if back is not None else None
            self.items.append((back, catalogue))

    def n_sources(self) -> int:
        return sum(len(c) for _, c in self.items if c is not None)

    def score(self, recs) -> float:
        """Weighted mean over crop groups of the robust Δmag scatter of the reconstructions (NaN if no group
        has sources)."""
        dmag = {False: [], True: []}
        for (back, catalogue), rec, crowded in zip(self.items, recs, self.crowded):
            if catalogue is None or len(catalogue) == 0:
                continue
            flux, _ = forced(rec, back, catalogue, self.e)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = flux / catalogue["flux"].to_numpy(float)
                dmag[bool(crowded)].append(np.where(ratio > 0, -2.5 * np.log10(ratio), np.nan))
        values = {"sparse": dmag[False], "crowded": dmag[True], "overall": dmag[False] + dmag[True]}
        total, weight = 0.0, 0.0
        for group, w in self.groups.items():
            d = np.concatenate(values.get(group) or [np.zeros(0)])
            d = d[np.isfinite(d)]
            if w <= 0 or d.size < MIN_SOURCES:
                continue
            total += w * 1.4826 * float(np.median(np.abs(d - np.median(d))))
            weight += w
        return total / weight if weight else float("nan")
