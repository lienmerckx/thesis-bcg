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

def window_starts(duration_seconds):
    return np.arange(0, duration_seconds - HR_WINDOW_SECONDS + 1e-9, HR_STEP_SECONDS)

def boolean_runs(mask):
    """Half-open (start, stop) index pairs of True runs."""
    edges = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def robust_zscore(values):
    """Median/MAD-based z-score, with a standard-deviation fallback."""
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - median))
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        scale = np.nanstd(values)
    if not np.isfinite(scale) or scale <= np.finfo(float).eps:
        return np.zeros_like(values)
    return (values - median) / scale


def bandpass_masked(x, fs, band, bad_mask, order=4):
    """Median-centre, zero flagged samples (no ringing from movement), zero-phase band-pass."""
    x = np.asarray(x, dtype=float)
    bad = np.asarray(bad_mask, bool) | ~np.isfinite(x)
    centred = np.where(bad, 0.0, x - np.median(x[~bad]))
    sos = butter(order, band, btype="bandpass", fs=fs, output="sos")
    guard = int(round(FILTER_EDGE_GUARD_SECONDS * fs))
    bad_guarded = binary_dilation(bad, iterations=guard) if guard > 0 and bad.any() else bad
    return sosfiltfilt(sos, centred), bad_guarded


def resample_with_mask(y, bad, fs_in, fs_out):
    ratio = Fraction(fs_out / fs_in).limit_denominator(200)
    y_ds = sp.resample_poly(y, ratio.numerator, ratio.denominator)
    idx = np.minimum(len(y) - 1, np.round(np.arange(len(y_ds)) / fs_out * fs_in).astype(int))
    # A downsampled sample is bad if any original sample in its neighbourhood was bad.
    half = int(np.ceil(fs_in / fs_out))
    bad_wide = maximum_filter1d(bad.astype(np.uint8), size=2 * half + 1) > 0
    return y_ds, bad_wide[idx]


def detrend_masked(y, valid, fs, seconds=2.0):
    """Remove the slow trend (moving average over `seconds`, valid samples only) so that a
    slow bump (movement tail, breathing modulation) does not make the ACF high at every
    short lag. Only beat-scale fluctuations remain."""
    valid = np.asarray(valid, bool)
    n = max(1, int(round(seconds * fs)))
    num = uniform_filter1d(np.where(valid, y, 0.0), n)
    den = uniform_filter1d(valid.astype(float), n)
    trend = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)
    return np.where(valid, y - trend, 0.0)


def masked_acf(y, valid, max_lag):
    """Normalised ACF over pairs of valid samples only (never bridges an artefact gap)."""
    valid = np.asarray(valid, bool)
    if valid.sum() < 3:
        return np.full(max_lag + 1, np.nan)
    y = np.where(valid, y - np.mean(y[valid]), 0.0)
    m = valid.astype(float)
    nfft = next_fast_len(2 * len(y))
    num = irfft(np.abs(rfft(y, nfft)) ** 2, nfft)[:max_lag + 1]
    pairs = np.round(irfft(np.abs(rfft(m, nfft)) ** 2, nfft)[:max_lag + 1])
    acf = num / np.maximum(pairs, 1)
    acf[pairs < 0.3 * valid.sum()] = np.nan
    return acf / acf[0] if acf[0] > 0 else np.full(max_lag + 1, np.nan)

def _rolling_sd(y, n):
    m = uniform_filter1d(y, n)
    m2 = uniform_filter1d(y * y, n)
    return np.sqrt(np.clip(m2 - m * m, 0, None))

def _runs_at_least(mask, n):
    """Keep only True runs of length >= n."""
    out = np.zeros_like(mask)
    for a, b in boolean_runs(mask):
        if b - a >= n:
            out[a:b] = True
    return out