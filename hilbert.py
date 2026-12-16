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

""" Baseline: Hilbert envelope method
Band-pass the BCG (default 0.7-5 Hz), take the magnitude of the analytic signal (Hilbert transform),
smooth it over 0.2 s and resample to 50 Hz: every heartbeat becomes one or two bumps. 

Per 30-s window, the envelope spectrum is whitened (divided by its running median over ±6 bpm) 
and every candidate HR f gets a score log(1+R(f)) + log(1+R(2f)) + log(1+R(3f)): 
the harmonic product spectrum of Noll (1970) on a whitened spectrum (Klapuri, 2006). 
A Viterbi tracker (Xie et al., 2019) picks one HR per window that has a high score 
and changes plausibly from window to window. 

Finally, envelope peaks at least 65% of the tracked period apart are detected, 
intervals within ±20% of the period are kept, and HR = 60 / median interval 
if at least 8 intervals agree within 5% with the tracked HR. 
The same cell defines the tracker, the metrics and the reference helpers 
used by both methods.

Expected outcome:
 Coverage is moderate (about 45% of in-bed windows), 
 because the peak step needs at least 8 clean beats that agree with the tracked HR.
 Where it fails there is no Hilbert HR. 
 Errors have two typical causes:
    1. The BCG beat gives two envelope bumps (J wave and a later wave), 
    so the envelope can look periodic at twice the HR. 
    Strong tracking limits this but cannot remove it on a night where it lasts for hours. 
    2. Heavy tracking follows short heart-rate surges (arousals) too slowly. 
    An earlier score (median floor, 1-10 Hz) locked onto about half the HR on faster hearts.
    The whitened score replaced it (Part 3, Section 5.8)."""

#1. Whole-night envelope extraction and smoothing
def hilbert_envelope_night(x, fs, bad_mask, passband=None, frontend=None):
    """Band-pass filter -> Hilbert/wavelet envelope -> 200 ms moving average -> resample to 50 Hz."""
    band = HIL_PASSBAND if passband is None else passband
    frontend = HIL_FRONTEND if frontend is None else frontend

    # Extract raw amplitude envelope (wavelet branch was tested, not adopted)
    if frontend == "wavelet":
        _, env, bad = cwt_band_night(x, fs, band, bad_mask)
    else:
        filtered, bad = bandpass_masked(x, fs, band, bad_mask, HIL_FILTER_ORDER)
        env = np.abs(sp.hilbert(filtered, N=next_fast_len(len(filtered)))[:len(filtered)])

    # Smooth over 200 ms and downsample to HIL_ENVELOPE_FS (50 Hz)
    env = uniform_filter1d(env, max(1, int(round(HIL_SMOOTHING_SECONDS * fs))))
    return resample_with_mask(env, bad, fs, HIL_ENVELOPE_FS)

# 2. Per-window candidate HR scoring (ACF+whitened harmonic product spectrum)
def hilbert_score_curve(seg, valid, fs_env=HIL_ENVELOPE_FS):
    """Computes normalized harmonic product score, raw ACF curve, and normalized PSD for one window.

    A BCG beat often gives TWO envelope bumps (J-complex + a later wave), so the envelope spectrum
    has power at HR and at 2xHR.
      HIL_SCORE = "whitened"     R = P / running median of P (+/- 6 bpm)  (spectral whitening)
      HIL_SCORE = "median_floor" R = P / median of P over the whole band (earlier score, kept for comparison)
    With the median floor, the falling envelope spectrum gives slow candidates a head start and the
    method locked onto about HR/2 on faster hearts (bias -11 bpm). Whitening removes
    that slope."""
    # Detrend (2 s) to remove slow drift, then evaluate masked ACF at candidate BPM lags
    max_lag = int(np.ceil(60 / HR_LIMITS_BPM[0] * fs_env)) + 2
    seg_d = detrend_masked(seg, valid, fs_env)
    acf = masked_acf(seg_d, valid, max_lag)
    raw = np.interp(60.0 / BPM_GRID * fs_env, np.arange(len(acf)), np.nan_to_num(acf, nan=0.0))

    # Compute zero-padded Hann-windowed power spectrum
    y = seg_d * np.hanning(len(seg))
    nfft = next_fast_len(8 * len(seg))
    psd = np.abs(rfft(y, nfft)) ** 2
    freqs_bpm = np.fft.rfftfreq(nfft, 1 / fs_env) * 60
    power_at = lambda f: np.interp(f, freqs_bpm, psd, right=0.0)

    # Whiten PSD against local running median (+/- 6 bpm) and sum log harmonics (k = 1..3)
    if HIL_SCORE == "whitened":
        k_med = max(3, int(round(2 * HIL_WHITEN_HALF_WIDTH_BPM / (freqs_bpm[1] - freqs_bpm[0]))) | 1)
        base = median_filter(psd, size=k_med, mode="nearest")
        rel = psd / np.maximum(base, 1e-12 * psd.max())
        score = sum(np.log1p(np.interp((k + 1) * BPM_GRID, freqs_bpm, rel, right=0.0)) for k in range(HIL_HPS_HARMONICS))
    else:
        band = (freqs_bpm >= HR_LIMITS_BPM[0] / 2) & (freqs_bpm <= HIL_HPS_HARMONICS * HR_LIMITS_BPM[1])
        floor = np.median(psd[band]) if band.any() and np.median(psd[band]) > 0 else 1.0
        score = sum(np.log1p(power_at((k + 1) * BPM_GRID) / floor) for k in range(HIL_HPS_HARMONICS))

    # Normalize score and spectrum to [0, 1]
    score = score - score.min()
    score = score / score.max() if score.max() > 0 else score
    spec = power_at(BPM_GRID)
    spec = spec / spec.max() if spec.max() > 0 else spec
    return score, raw, spec

# 3. Period-guided envelope peak detection and interval HR estimation
def envelope_peaks_hr(env, valid, period_s, fs_env=HIL_ENVELOPE_FS):
    """Detects envelope peaks guided by period_s and returns 60 / median accepted interval."""
    # Initialize default output dictionary and verify minimum valid duration
    valid = np.asarray(valid, bool)
    out = {"peaks": np.array([], int), "intervals": np.array([]), "accepted": np.array([], bool),
           "hr_bpm": np.nan, "n_accepted": 0}
    if not np.isfinite(period_s) or valid.sum() < 2 * period_s * fs_env:
        return out

    # Normalize valid envelope samples and find candidate peaks spaced by at least the minimum fraction
    z = np.where(valid, robust_zscore(np.where(valid, env, np.nan)), np.nan)
    z_filled = np.where(valid, z, np.nanmin(z))
    peaks, _ = sp.find_peaks(z_filled, distance=max(1, int(HIL_PEAK_DISTANCE_FRACTION * period_s * fs_env)),
                             prominence=max(0.5, 0.25 * np.nanpercentile(z, 90)))
    peaks = peaks[valid[peaks]]
    if len(peaks) < 2:
        out["peaks"] = peaks
        return out

    # Refine peak timestamps via parabolic interpolation around interior peaks
    refined = peaks.astype(float)
    inner = (peaks > 0) & (peaks < len(env) - 1)
    p = peaks[inner]
    a, b, c = env[p - 1], env[p], env[p + 1]
    den = a - 2 * b + c
    refined[inner] = p + np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0).clip(-0.5, 0.5)

    # Filter inter-beat intervals to exclude artefact crossings and large period deviations,
    # then compute HR from the median accepted interval if enough intervals pass
    intervals = np.diff(refined / fs_env)
    bad_cum = np.cumsum(~valid)
    accepted = ((bad_cum[peaks[1:]] == bad_cum[peaks[:-1]])
                & (np.abs(intervals - period_s) <= HIL_INTERVAL_TOLERANCE * period_s))
    out.update(peaks=peaks, intervals=intervals, accepted=accepted, n_accepted=int(accepted.sum()))
    if accepted.sum() >= MIN_ACCEPTED_INTERVALS:
        out["hr_bpm"] = float(60.0 / np.median(intervals[accepted]))
    return out

# 4. Whole night pipeline, Viterbi tracking, validation and diagnostic colums
"""ALTERNATIVE estimators (columns alt_*), computed on exactly the same windows:
      alt_tracked_score   tracked period score, no peak step
      alt_peaks_only      peak-based HR only where the peak step succeeds (no fallback)
      alt_score_untracked   period-score maximum per window (no night-long tracking)
      alt_acf_untracked   highest envelope-ACF peak per window (period from the ACF alone)
      alt_fft_peak        plain envelope-spectrum maximum per window
      alt_peaks_untracked envelope peaks guided by the untracked period score (no tracking)"""

def estimate_hr_hilbert(x, fs, bad_mask, passband=None, frontend=None):
    """Runs whole-night Hilbert HR estimation and stores comparison baselines (alt_*)."""
    # Extract envelope and score every 30-s window (plus single-window baselines)
    env, env_bad = hilbert_envelope_night(x, fs, bad_mask, passband, frontend)
    win = int(round(HR_WINDOW_SECONDS * HIL_ENVELOPE_FS))
    starts = window_starts(len(x) / fs)
    scores = np.zeros((len(starts), len(BPM_GRID)))
    raw_curves = np.zeros_like(scores)
    rows = []
    for i, st in enumerate(starts):
        s = int(round(st * HIL_ENVELOPE_FS))
        seg, valid = env[s:s + win], ~env_bad[s:s + win]
        usable = len(seg) == win and (1 - valid.mean()) <= MAX_BAD_TIME_FRACTION
        alt = {"alt_score_untracked": np.nan, "alt_acf_untracked": np.nan, "alt_fft_peak": np.nan}
        if usable:
            score, raw, spec = hilbert_score_curve(seg, valid)
            scores[i] = score
            raw_curves[i] = raw
            alt["alt_score_untracked"] = BPM_GRID[np.argmax(score)]
            alt["alt_fft_peak"] = BPM_GRID[np.argmax(spec)]
            lm = sp.argrelmax(np.r_[-np.inf, raw, -np.inf])[0] - 1
            alt["alt_acf_untracked"] = BPM_GRID[lm[np.argmax(raw[lm])]] if len(lm) else np.nan
        rows.append({"start_seconds": st, "bad_time_fraction": 1 - valid.mean() if len(seg) else 1.0,
                     "quality_usable": usable, **alt})

    # Assemble the window DataFrame and run Viterbi tracking across the night to smooth HR estimates
    res = pd.DataFrame(rows)
    res["midpoint_seconds"] = res.start_seconds + HR_WINDOW_SECONDS / 2
    tracked = track_hr_viterbi(scores, weight=HIL_TRACK_WEIGHT)
    gi = np.clip(np.searchsorted(BPM_GRID, tracked), 0, len(BPM_GRID) - 1)
    res["hr_tracked_bpm"] = np.where(res.quality_usable, tracked, np.nan)
    res["alt_tracked_score"] = res.hr_tracked_bpm
    # Confidence score = height of the envelope ACF at the tracked period (absolute, 0-1)
    res["score"] = np.where(res.quality_usable, raw_curves[np.arange(len(starts)), gi], np.nan)

    # Run period-guided peak detection per window using both tracked and untracked HR periods
    est, n_acc, est_untracked = [], [], []
    for i, st in enumerate(starts):
        if not res.quality_usable.iat[i]:
            est.append(np.nan); n_acc.append(0); est_untracked.append(np.nan); continue
        s = int(round(st * HIL_ENVELOPE_FS))
        seg, valid = env[s:s + win], ~env_bad[s:s + win]
        det = envelope_peaks_hr(seg, valid, 60.0 / tracked[i])
        est.append(det["hr_bpm"]); n_acc.append(det["n_accepted"])
        est_untracked.append(envelope_peaks_hr(seg, valid, 60.0 / res.alt_score_untracked.iat[i])["hr_bpm"])
    res["hr_bpm"] = est
    res["alt_peaks_untracked"] = est_untracked
    res["accepted_intervals"] = n_acc

    # Check agreement between peak-based HR and tracked HR; drop failed windows with no fallback
    res["peak_agreement"] = (res.hr_bpm / res.hr_tracked_bpm - 1).abs()          # diagnostic
    peaks_ok = res.hr_bpm.notna() & (res.peak_agreement <= AGREEMENT_TOLERANCE)
    # peak-based HR only (no fallback), for the comparison in Part 3, Section 2.4
    res["alt_peaks_only"] = res.hr_bpm.where(peaks_ok)
    res["hr_source"] = np.where(peaks_ok, "peaks", "none")
    # where the peak step fails the window gets no HR (the tracked envelope HR is often far too low)
    res.loc[res.hr_source == "none", "hr_bpm"] = np.nan

    # Compute final agreement, confidence flags, and human-readable status labels
    res["agreement"] = (res.hr_bpm / res.hr_tracked_bpm - 1).abs()            # final estimate vs tracked
    low_score = (res.score.fillna(-1) < MIN_ACF_SCORE) if MIN_ACF_SCORE > 0 else pd.Series(False, index=res.index)
    res["confident"] = res.hr_bpm.notna() & ~low_score          # MIN_ACF_SCORE = 0: no score gate at all
    res["status"] = np.select(
        [~res.quality_usable, res.hr_bpm.isna(), low_score],
        ["Rejected: signal quality", "No estimate", "Low ACF score"], default="Estimated (peaks)")
    return res, env, env_bad