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

""" Peak detection algorithm
Detects J-wave peaks directly on 0.7–5 Hz band-passed BCG per 30-s window
without an envelope, period score, or tracking:
    1. Peak detection: 
    Finds local maxima spaced by at least a minimum distance
    either fixed (`PK_MIN_DISTANCE_S` = 0.7 s, capping HR at ~86 bpm) 
    or adaptive (`PK_ADAPTIVE_PASSES` passes using `PK_ADAPTIVE_FRACTION` times 
    the running-median HR period, clipped to `PK_DISTANCE_LIMITS_S` of 0.4–0.9 s)
    to exclude secondary intra-beat waves while accommodating faster rates.
    2. Prominence & interval filtering: 
    Keeps peaks with prominence ≥ `PK_PROMINENCE_MAD` × window MAD,
    then retains consecutive intervals that do not cross an artefact and fall within 40–150 bpm.
    3. HR calculation: 
    Reports `HR = 60 / median(interval)` when at least `PK_MIN_INTERVALS` intervals remain.

Expected outcome & failure modes:
 Achieves ~97% in-bed coverage and relies heavily on artefact masking 
 (movement creates large false peaks: Part 3, Sec. 5.6). 
 Typical errors arise from missed beats (doubled intervals / underestimated HR), 
 double detections of later beat waves (halved intervals / overestimated HR), 
 and running-median lag during rapid HR surges."""

def _peaks_fixed_pass(filtered, bad, fs, dist, k):
    """The original pass: one minimum distance for the whole night (peaks found once on the whole signal)."""
    pk, props = sp.find_peaks(filtered, distance=max(1, int(dist * fs)), prominence=0)
    prom = props["prominences"]
    bad_cum = np.cumsum(bad)
    starts = window_starts(len(filtered) / fs)
    win = int(HR_WINDOW_SECONDS * fs)
    a_idx = (starts * fs).astype(int)
    i0, i1 = np.searchsorted(pk, a_idx), np.searchsorted(pk, a_idx + win)
    rows = []
    for i, a in enumerate(a_idx):
        seg_ok = ~bad[a:a + win]
        usable = seg_ok.size == win and seg_ok.mean() >= 1 - MAX_BAD_TIME_FRACTION
        hr, n_ok, conf = np.nan, 0, np.nan
        if usable:
            seg = filtered[a:a + win][seg_ok]
            scale = np.median(np.abs(seg - np.median(seg))) + 1e-12
            p = pk[i0[i]:i1[i]]
            p = p[(prom[i0[i]:i1[i]] >= k * scale) & ~bad[p]]
            if len(p) >= 2:
                iv = np.diff(p) / fs
                ok = ((bad_cum[p[1:]] == bad_cum[p[:-1]]) & (iv >= 60 / HR_LIMITS_BPM[1]) & (iv <= 60 / HR_LIMITS_BPM[0]))
                n_ok = int(ok.sum())
                if n_ok >= PK_MIN_INTERVALS:
                    med = np.median(iv[ok]); hr = 60.0 / med
                    conf = float(np.mean(np.abs(iv[ok] - med) <= 0.2 * med))
        rows.append({"start_seconds": starts[i], "quality_usable": usable, "hr_bpm": hr,
                     "accepted_intervals": n_ok, "score": conf})
    res = pd.DataFrame(rows)
    res["min_distance_s"] = dist
    return res, pk


def _peaks_one_pass(filtered, bad, fs, starts, dist_s, k):
    """One pass over all windows with a minimum peak distance per window (array, seconds)."""
    bad_cum = np.cumsum(bad)
    win = int(HR_WINDOW_SECONDS * fs)
    rows, kept = [], []
    for i, st in enumerate(starts):
        a = int(st * fs)
        seg_ok = ~bad[a:a + win]
        usable = seg_ok.size == win and seg_ok.mean() >= 1 - MAX_BAD_TIME_FRACTION
        hr, n_ok, conf = np.nan, 0, np.nan
        if usable:
            seg = filtered[a:a + win]
            scale = np.median(np.abs(seg[seg_ok] - np.median(seg[seg_ok]))) + 1e-12
            p, props = sp.find_peaks(seg, distance=max(1, int(dist_s[i] * fs)), prominence=0)
            p = p[props["prominences"] >= k * scale] + a
            p = p[~bad[p]]
            kept.append(p)
            if len(p) >= 2:
                iv = np.diff(p) / fs
                ok = ((bad_cum[p[1:]] == bad_cum[p[:-1]]) & (iv >= 60 / HR_LIMITS_BPM[1]) & (iv <= 60 / HR_LIMITS_BPM[0]))
                n_ok = int(ok.sum())
                if n_ok >= PK_MIN_INTERVALS:
                    med = np.median(iv[ok]); hr = 60.0 / med
                    conf = float(np.mean(np.abs(iv[ok] - med) <= 0.2 * med))
        rows.append({"start_seconds": st, "quality_usable": usable, "hr_bpm": hr,
                     "accepted_intervals": n_ok, "score": conf, "min_distance_s": dist_s[i]})
    peaks = np.unique(np.concatenate(kept)) if kept else np.array([], int)
    return pd.DataFrame(rows), peaks


def estimate_hr_peaks(x, fs, bad_mask, passband=None, min_distance_s=None, prominence_mad=None, distance_mode=None):
    """Whole night, one row per 30-s window: hr_bpm, accepted intervals, confidence (share of
    accepted intervals within +/-20% of their median), the minimum distance used, and status."""
    band = PK_PASSBAND if passband is None else passband
    dist = PK_MIN_DISTANCE_S if min_distance_s is None else min_distance_s
    k = PK_PROMINENCE_MAD if prominence_mad is None else prominence_mad
    mode = PK_DISTANCE_MODE if distance_mode is None else distance_mode
    filtered, bad = bandpass_masked(x, fs, band, bad_mask)
    starts = window_starts(len(x) / fs)
    res, pk = _peaks_fixed_pass(filtered, bad, fs, dist, k)
    if mode == "adaptive":
        for _ in range(PK_ADAPTIVE_PASSES):
            n = 2 * PK_ADAPTIVE_HALF_WINDOWS + 1
            med = res.hr_bpm.rolling(n, center=True, min_periods=3).median().ffill().bfill().fillna(60.0)
            dist_s = np.clip(PK_ADAPTIVE_FRACTION * 60.0 / med.to_numpy(), *PK_DISTANCE_LIMITS_S)
            res, pk = _peaks_one_pass(filtered, bad, fs, starts, dist_s, k)
    res["midpoint_seconds"] = res.start_seconds + HR_WINDOW_SECONDS / 2
    res["confident"] = res.hr_bpm.notna()
    res["agreement"] = 0.0
    res["status"] = np.select([~res.quality_usable, res.hr_bpm.isna()],
                              ["Rejected: signal quality", "No estimate"], default="Estimated (peaks)")
    return res, filtered, pk