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

def track_hr_viterbi(scores, bpm_grid=BPM_GRID, scale=TRACK_LAPLACE_SCALE_BPM, weight=TRACK_SCORE_WEIGHT):
    """One HR per window: high periodicity score and plausible change between windows.
    Windows without data carry score 0 and are bridged. The reference is never used."""
    scores = np.nan_to_num(np.asarray(scores, float), nan=0.0)
    n_win, n_grid = scores.shape
    transition = -np.abs(bpm_grid[:, None] - bpm_grid[None, :]) / scale
    log_p = weight * scores[0].copy()
    back = np.zeros((n_win, n_grid), dtype=np.int32)
    for i in range(1, n_win):
        cand = log_p[None, :] + transition
        back[i] = np.argmax(cand, axis=1)
        log_p = cand[np.arange(n_grid), back[i]] + weight * scores[i]
    path = np.zeros(n_win, dtype=int)
    path[-1] = int(np.argmax(log_p))
    for i in range(n_win - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return bpm_grid[path]

def add_quality(res, qres, fs):
    """Attach the Part 2 window features (heart SQI, time per label, movement fractions) and apply
    the window rules (out of bed: not counted; too much artefact: no HR, counted as a failure)."""
    feats = window_quality_features(qres, res.start_seconds.to_numpy(), HR_WINDOW_SECONDS, fs)
    res = pd.concat([res.reset_index(drop=True), feats], axis=1)
    # Separate window rules: out of bed (not counted) and too many artefacts (counted as failure).
    # Neither gets an HR value, so neither can enter the evaluation.
    artefact = res.frac_artefact > MAX_ARTEFACT_FRACTION
    if not USE_QUALITY_CONTROL:
        artefact = pd.Series(False, index=res.index)
    reject = res.out_of_bed | artefact
    res.loc[res.out_of_bed, "status"] = "Out of bed"
    res.loc[~res.out_of_bed & artefact, "status"] = "Rejected: movement / artefact"
    res["quality_usable"] = res.quality_usable & ~reject
    res["confident"] = res.confident & ~reject
    for col in [c for c in res.columns if c == "hr_bpm" or c.startswith("alt_") or c == "hr_tracked_bpm"]:
        res.loc[reject, col] = np.nan
    return res

# For wrong-rhythm check (Hilbert vs. peak detection):
def lock_flags_night(hil_hr, hil_ok, pk_hr, pk_ok, ratio_limit=None, half=None, min_pairs=None):
    """One night, windows in time order. Returns (flag, running ratio). A window is flagged when the running
    median of Hilbert HR / peak-detection HR (only windows where both give an HR) lies outside
    [1 / ratio_limit, ratio_limit]. Stretches without enough pairs take the ratio of the whole night,
    so a night that is locked from start to end is flagged everywhere."""
    ratio_limit = HIL_LOCK_RATIO if ratio_limit is None else ratio_limit
    half = HIL_LOCK_HALF_WINDOWS if half is None else half
    min_pairs = HIL_LOCK_MIN_PAIRS if min_pairs is None else min_pairs
    ratio = (pd.Series(np.asarray(hil_hr, float)) / pd.Series(np.asarray(pk_hr, float))).where(
        pd.Series(np.asarray(hil_ok, bool)) & pd.Series(np.asarray(pk_ok, bool)))
    med = ratio.rolling(2 * half + 1, center=True, min_periods=min_pairs).median().ffill(limit=half).bfill(limit=half)
    med = med.fillna(ratio.median())
    flag = ((med > ratio_limit) | (med < 1 / ratio_limit)).fillna(False)
    return flag.to_numpy(bool), med.to_numpy()

"""[Tested, not adopted] Wavelet front end (CWT, Gaus2)
It is a continuous wavelet transform with a Gaus2 (Mexican-hat) wavelet 
over the heart-rate band, after Sadek & Abdulrazak (2021), 
whose best wavelet method used this wavelet. 
It replaces the Butterworth band-pass (and, for the Hilbert baseline, the Hilbert envelope) 
at the very start of both HR methods.

Result: This wavelet front end was tested as an alternative for the Butterworth band-pass filter 
in both heart-rate methods, but no gain was found, and thus it was not implemented in the final method. 
The code below stays only so the comparison can be rerun (Part 3, Sections 2.3, 4.3 and 5.4).

Parameters: `WAVELET_N_SCALES` (12 in the notebook).

The functions are only called when `frontend = "wavelet"`"""
# The final method uses the Butterworth band-pass (frontend = "butter").
def gaus2_kernel(f_centre, fs):
    """Gaus2 (Mexican-hat / second derivative of a Gaussian) wavelet with its spectral peak at
    f_centre: psi(t) = (1 - t^2/a^2) exp(-t^2 / 2a^2), peak frequency sqrt(2)/(2*pi*a).
    Sadek & Abdulrazak (2021) found CWT with Gaus2 the best of their wavelet HR methods."""
    a = np.sqrt(2) / (2 * np.pi * f_centre)
    t = np.arange(-int(5 * a * fs), int(5 * a * fs) + 1) / fs
    k = (1 - t ** 2 / a ** 2) * np.exp(-t ** 2 / (2 * a ** 2))
    k -= k.mean()                       # zero mean: no DC leakage
    return k / np.sqrt(np.sum(k ** 2))  # unit energy: scales are comparable

def cwt_band_night(x, fs, band, bad_mask):
    """Continuous wavelet transform over the band (Gaus2, WAVELET_N_SCALES scales).
    Returns (band signal = mean of the normalised scale coefficients, scalogram envelope =
    RMS over the normalised scales, guarded bad mask). Each scale has its own time resolution
    (short for high frequencies, long for low ones): the wavelet advantage for non-stationary
    signals. Two steps make it usable on BCG:
      1. breathing is removed first with a zero-phase high-pass at the lower band edge. Gaus2 has
         a wide frequency response, and breathing is ~10x stronger than the heartbeat, so
         without this the low scales are dominated by breathing (Sadek & Abdulrazak also
         band-pass filter before their wavelet step);
      2. every scale is divided by its own median absolute value, so all scales contribute
         equally (otherwise the long, low-frequency kernels dominate the sum).
    Flagged samples are zeroed first, as for the Butterworth filter."""
    x = np.asarray(x, dtype=float)
    bad = np.asarray(bad_mask, bool) | ~np.isfinite(x)
    centred = np.where(bad, 0.0, x - np.median(x[~bad]))
    sos = butter(4, band[0], btype="highpass", fs=fs, output="sos")
    centred = sosfiltfilt(sos, centred)
    freqs = np.geomspace(band[0], band[1], WAVELET_N_SCALES)
    total = np.zeros(len(x)); energy = np.zeros(len(x))
    for f in freqs:
        c = sp.fftconvolve(centred, gaus2_kernel(f, fs), mode="same")
        scale = np.median(np.abs(c[~bad])) if (~bad).any() else 1.0
        c = c / (scale if scale > 0 else 1.0)
        total += c; energy += c ** 2
    guard = int(round(FILTER_EDGE_GUARD_SECONDS * fs))
    bad_guarded = binary_dilation(bad, iterations=guard) if guard > 0 and bad.any() else bad
    return total / len(freqs), np.sqrt(energy), bad_guarded