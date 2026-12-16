import csv, json, re, warnings
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal as sp
from scipy import signal, stats
from scipy.signal import butter, sosfiltfilt, find_peaks, welch
from scipy.fft import next_fast_len, rfft, irfft
from scipy.ndimage import uniform_filter1d, maximum_filter1d, binary_dilation, median_filter
from scipy.stats import theilslopes
try:
    from IPython.display import display
except ImportError:          # when run as a script
    display = print
from config import *

from signal_utils import *
from quality import *
from hr_common import *

# Helper functions: 
def _bands_to_run(passband):
    """None -> the configured band(s); one band (lo, hi) -> that band; a tuple of bands -> those bands."""
    if passband is None:
        return tuple(tuple(b) for b in BRU_COMBINED_BANDS)
    if np.isscalar(passband[0]):
        return (tuple(passband),)
    return tuple(tuple(b) for b in passband)


def _normalise_rows(s):
    mx = s.max(axis=1, keepdims=True)
    return np.divide(s, mx, out=np.zeros_like(s), where=mx > 0)

# Brüser local estimates algorithm
def bruser_local_estimates(x, fs, bad_mask, passband, frontend=None):
    """For every analysis point c (every 0.5 s) and candidate interval N, compare the
    signal one interval BEFORE c with the signal one interval AFTER c:

        ACF:  S_corr(N) = mean_{v=0..N}  w[c+v] * w[c+v-N]       (similar shape -> large)
        AMDF: S_amdf(N) = mean_{v=0..N} |w[c+v] - w[c+v-N]|      (similar shape -> small)
        MAP:  S_map(N)  = max_{v=0..N} (w[c+v] + w[c+v-N])       (two J-peaks N apart -> large)
                          / (max_{v} w[c+v] + max_{v} w[c+v-N])

    MAP is normalised: without the denominator, the maximum is taken over a window of N+1
    samples, so a LONGER candidate interval always has more chances of a large sum and MAP
    would prefer long intervals. Dividing by the largest value in each of the two segments
    makes S_map = 1 exactly when the two largest peaks are N apart, whatever N is.

    Each estimator is scaled to a probability-like curve over N, and the curves of
    BRU_ESTIMATORS are AVERAGED. Design choices (deviations from Brueser et al.):
        - Averaging instead of multiplying: a product is only as good as its worst estimator;
        with the mean, one estimator that locks onto a wrong interval only adds a smaller
        second bump, and the interval on which the others agree still wins.
        - AMDF is computed (Part 3, Section 4.4 reports it on its own) but not combined: it is the least
        robust of the three (a mean DIFFERENCE also matches the J-wave onto a later wave of the
        beat), and on real nights it never improved the combination.
    The method needs no template and no envelope peak per beat.
    """
    # 1. Band-pass filter and resample to working rate BRU_FS
    band = passband
    frontend = BRU_FRONTEND if frontend is None else frontend
    if frontend == "wavelet":                 # [tested, not adopted] CWT (Gaus2) band signal (Part 3, Section 1.1)
        filtered, _, bad = cwt_band_night(x, fs, band, bad_mask)
    else:
        filtered, bad = bandpass_masked(x, fs, band, bad_mask)
    w, wbad = resample_with_mask(filtered, bad, fs, BRU_FS)

    # 2. Lag grid, analysis centres, and artefact-free centre mask
    n = len(w)
    n_min = int(np.floor(60 / HR_LIMITS_BPM[1] * BRU_FS))
    n_max = int(np.ceil(60 / HR_LIMITS_BPM[0] * BRU_FS))
    lags = np.arange(n_min, n_max + 1)
    step = int(round(BRU_STEP_SECONDS * BRU_FS))
    centres = np.arange(n_max, n - n_max - 1, step)

    # A centre is usable only if no flagged sample lies within +/- n_max of it.
    bad_cum = np.r_[0, np.cumsum(wbad)]
    centre_ok = (bad_cum[centres + n_max + 1] - bad_cum[centres - n_max]) == 0

    # 3. Compute ACF, AMDF, and normalised MAP across candidate lags N
    corr = np.empty((len(centres), len(lags)))
    amdf = np.empty_like(corr)
    mapp = np.empty_like(corr)
    for j, N in enumerate(lags):
        # largest value in the segment after c ([c, c+N]) and before c ([c-N, c])
        fwd_max = maximum_filter1d(w, size=N + 1, origin=-((N + 1) // 2))
        bwd_max = maximum_filter1d(w, size=N + 1, origin=N // 2)
        prod = np.zeros(n); diff = np.zeros(n); summ = np.full(n, -np.inf)
        prod[N:] = w[N:] * w[:-N]
        diff[N:] = np.abs(w[N:] - w[:-N])
        summ[N:] = w[N:] + w[:-N]
        cp = np.r_[0, np.cumsum(prod)]; cd = np.r_[0, np.cumsum(diff)]
        corr[:, j] = (cp[centres + N + 1] - cp[centres]) / (N + 1)
        amdf[:, j] = (cd[centres + N + 1] - cd[centres]) / (N + 1)
        # max over v in [c, c+N]: forward-looking running maximum of length N+1
        runmax = maximum_filter1d(summ, size=N + 1, origin=-((N + 1) // 2))   # verified: covers [c, c+N]
        denom = fwd_max[centres] + bwd_max[centres]
        mapp[:, j] = np.where(denom > 0, runmax[centres] / np.where(denom > 0, denom, 1.0), 0.0)

    # 4. Convert estimator curves to probability-like curves and average selected estimators
    def to_prob(s):
        s = s - s.min(axis=1, keepdims=True)
        tot = s.sum(axis=1, keepdims=True)
        return np.divide(s, tot, out=np.full_like(s, 1 / s.shape[1]), where=tot > 0)

    p_corr, p_amdf, p_map = to_prob(corr), to_prob(amdf.max(axis=1, keepdims=True) - amdf), to_prob(mapp)
    singles = {"ACF": p_corr, "AMDF": p_amdf, "MAP": p_map}      # each one on its own: Part 3, Section 4.4
    joint = to_prob(np.mean([singles[k] for k in BRU_ESTIMATORS], axis=0))

    # 5. Parabolic lag refinement, quality score, and output table
    # Local interval = argmax (parabolic refinement); quality = peak / mean ("peakedness").
    k = np.argmax(joint, axis=1)
    kk = np.clip(k, 1, len(lags) - 2)
    a, b, c = joint[np.arange(len(k)), kk - 1], joint[np.arange(len(k)), kk], joint[np.arange(len(k)), kk + 1]
    den = a - 2 * b + c
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = np.where(np.abs(den) > 1e-15, 0.5 * (a - c) / den, 0.0).clip(-0.5, 0.5)
    interval = (lags[kk] + delta) / BRU_FS
    quality = joint.max(axis=1) * len(lags)
    return pd.DataFrame({"time_seconds": centres / BRU_FS, "interval_s": interval,
                         "quality": quality, "usable": centre_ok}), joint, lags, w, wbad, singles

def bruser_window_curves(x, fs, bad_mask, band, frontend=None):
    """One band: local estimates every 0.5 s, then one fused curve per 30-s window (mean of the
    local curves of its usable analysis points), on the BPM grid and scaled to a maximum of 1."""
    # 1. Compute local estimates for this band and map lags onto BPM_GRID
    local, joint, lags, w, wbad, singles = bruser_local_estimates(x, fs, bad_mask, band, frontend)
    bpm_of_lag = 60 * BRU_FS / lags                              # decreasing
    starts = window_starts(len(x) / fs)
    t_loc = local.time_seconds.to_numpy(); ok_loc = local.usable.to_numpy()
    scores = np.zeros((len(starts), len(BPM_GRID)))
    single_scores = {k: np.zeros_like(scores) for k in singles}
    usable = np.zeros(len(starts), bool)
    n_good = np.zeros(len(starts)); n_sel = np.zeros(len(starts))
    alt_untracked = np.full(len(starts), np.nan); alt_local = np.full(len(starts), np.nan)

    # 2. Aggregate usable local curves per 30-s window and compute untracked / local alternatives
    for i, st in enumerate(starts):
        sel = (t_loc >= st) & (t_loc < st + HR_WINDOW_SECONDS)
        good = sel & ok_loc
        n_good[i], n_sel[i] = good.sum(), sel.sum()
        usable[i] = sel.sum() > 0 and good.sum() >= (1 - MAX_BAD_TIME_FRACTION) * sel.sum()
        if good.sum() == 0:
            continue
        curve_bpm = np.interp(BPM_GRID, bpm_of_lag[::-1], joint[good].mean(axis=0)[::-1])
        scores[i] = curve_bpm / curve_bpm.max() if curve_bpm.max() > 0 else curve_bpm
        alt_untracked[i] = BPM_GRID[np.argmax(curve_bpm)]
        alt_local[i] = 60.0 / np.median(local.interval_s.to_numpy()[good])
        for k, pk in singles.items():
            cb = np.interp(BPM_GRID, bpm_of_lag[::-1], pk[good].mean(axis=0)[::-1])
            single_scores[k][i] = cb / cb.max() if cb.max() > 0 else 0

    # 3. Zero out unusable windows and return band results
    scores[~usable] = 0
    for v in single_scores.values():
        v[~usable] = 0
    return {"band": band, "starts": starts, "scores": scores, "single_scores": single_scores, "usable": usable,
            "alt_curve_untracked": alt_untracked, "alt_local_median": alt_local,
            "local": local.assign(band=f"{band[0]:g}-{band[1]:g} Hz"), "internals": (joint, lags, w, wbad)}

def estimate_hr_bruser(x, fs, bad_mask, passband=None, frontend=None):
    """Whole night: window curves per band -> average over the bands -> night-long tracking -> HR.

    passband=None runs the two bands of BRU_COMBINED_BANDS; a single band (lo, hi) runs that
    band only (band comparison of Part 3, Section 4.3). With several bands, a window is usable only if it is usable in
    every band, and the window curves are averaged before tracking: the true beat interval has support
    in both bands, a wave inside the beat (1-10 Hz, slow hearts) or a too-slow peak (0.7-5 Hz, fast
    hearts) only in one. Final HR: the tracked maximum of the averaged
    fused curve. Stored alternatives (same windows): alt_refined (median of the local intervals within
    +/-15% of the tracked interval, the original refinement step), alt_tracked_curve, alt_curve_untracked
    (no tracking), alt_local_median (no tracking, no filter), and alt_acf_only / alt_amdf_only /
    alt_map_only (the same pipeline with one estimator). Confidence score ('score'): share of local
    intervals within +/-15% of the tracked interval. The reference is never used.
    Returns (windows, local estimates of all bands, {band: (joint, lags, w, wbad)})."""
    # 1. Run per-band window curves and fuse across bands
    bands = _bands_to_run(passband)
    parts = [bruser_window_curves(x, fs, bad_mask, b, frontend) for b in bands]
    starts = parts[0]["starts"]
    usable = np.logical_and.reduce([p["usable"] for p in parts])
    scores = _normalise_rows(np.mean([p["scores"] for p in parts], axis=0))
    single_scores = {k: _normalise_rows(np.mean([p["single_scores"][k] for p in parts], axis=0))
                     for k in parts[0]["single_scores"]}
    local = pd.concat([p["local"] for p in parts], ignore_index=True).sort_values("time_seconds", kind="stable")

    # 2. Assemble baseline window table and untracked/local alternative estimates
    with warnings.catch_warnings():                        # windows unusable in every band: all-NaN
        warnings.simplefilter("ignore", category=RuntimeWarning)
        alt_untracked = np.nanmean([p["alt_curve_untracked"] for p in parts], axis=0)
        alt_local = np.nanmedian([p["alt_local_median"] for p in parts], axis=0)
    res = pd.DataFrame({"start_seconds": starts, "quality_usable": usable,
                        "alt_curve_untracked": np.where(usable, alt_untracked, np.nan),
                        "alt_local_median": np.where(usable, alt_local, np.nan)})
    res["midpoint_seconds"] = res.start_seconds + HR_WINDOW_SECONDS / 2

    # 3. Run Viterbi tracking on fused and single-estimator curves
    tracked = track_hr_viterbi(scores, weight=BRU_TRACK_WEIGHT)
    res["hr_tracked_bpm"] = np.where(usable, tracked, np.nan)
    res["alt_tracked_curve"] = res.hr_tracked_bpm
    for k, sc in single_scores.items():
        res[f"alt_{k.lower()}_only"] = np.where(usable, track_hr_viterbi(sc, weight=BRU_TRACK_WEIGHT), np.nan)

    # 4. Compute local interval consistency, refined HR, confidence flags, and status labels
    # Local intervals within +/-15% of the tracked interval: consistency score and refined HR
    t_loc = local.time_seconds.to_numpy(); ok_loc = local.usable.to_numpy()
    iv = local.interval_s.to_numpy(); qual = local.quality.to_numpy()
    refined, q, n_acc, frac = [], [], [], []
    for i, st in enumerate(starts):
        if not usable[i]:
            refined.append(np.nan); q.append(np.nan); n_acc.append(0); frac.append(np.nan); continue
        sel = (t_loc >= st) & (t_loc < st + HR_WINDOW_SECONDS) & ok_loc
        T = 60.0 / tracked[i]
        acc = sel & (np.abs(iv - T) <= BRU_LOCAL_TOLERANCE * T)
        n_acc.append(int(acc.sum())); frac.append(acc.sum() / max(sel.sum(), 1))
        q.append(float(np.median(qual[sel])) if sel.any() else np.nan)
        refined.append(60.0 / np.median(iv[acc]) if acc.sum() >= MIN_ACCEPTED_INTERVALS else np.nan)
    res["alt_refined"] = refined
    res["peakedness"] = q                  # median local peak/mean of the fused curve (reported only)
    res["accepted_intervals"] = n_acc
    res["accepted_fraction"] = frac
    res["score"] = res.accepted_fraction   # consistency of the local intervals with the tracked HR
    res["refine_agreement"] = (res.alt_refined / res.hr_tracked_bpm - 1).abs()      # diagnostic
    refined_ok = res.alt_refined.notna() & (res.refine_agreement <= AGREEMENT_TOLERANCE)
    res["alt_refined"] = res.alt_refined.where(refined_ok)
    res["hr_bpm"] = res.hr_tracked_bpm                    # final HR: tracked maximum of the fused curve
    res["hr_source"] = np.where(usable, "tracked", "none")
    res.loc[res.hr_source == "none", "hr_bpm"] = np.nan
    res["agreement"] = (res.hr_bpm / res.hr_tracked_bpm - 1).abs()
    res["confident"] = (res.hr_bpm.notna() & (res.score.fillna(0) >= MIN_BRU_CONSISTENCY))
    res["status"] = np.select(
        [~res.quality_usable, res.hr_bpm.isna(), res.score.fillna(0) < MIN_BRU_CONSISTENCY],
        ["Rejected: signal quality", "No estimate", "Local intervals inconsistent"],
        default="Estimated (tracked)")
    label = " + ".join(f"{b[0]:g}-{b[1]:g} Hz" for b in bands)
    res["passband"] = label
    res.attrs["passband"] = bands if len(bands) > 1 else bands[0]
    res.attrs["passband_label"] = label
    return res, local, {b: p["internals"] for b, p in zip(bands, parts)}