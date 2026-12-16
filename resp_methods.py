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

from bcg_io import *
from signal_utils import *
from quality import *
from hr_common import *

"""Respiratory rate functions:
The BCG is band-passed at 0.08–0.7 Hz (breathing, without the heartbeat) 
and resampled to 10 Hz. 
Per 60-s window (step 15 s), a harmonic-sum spectrum over 3 harmonics 
scores every candidate rate and a Viterbi tracker gives one rate per window. 

Breath peaks at least 0.6 × the tracked period apart give a second rate.
The window is confident if the breathing signal repeats (ACF ≥ 0.3) 
and both rates agree within 10%. 

The belt reference is processed in the same way as the Polar RR reference."""
def resp_signal_night(x, fs, bad_mask):
    """BCG -> breathing signal: zero flagged samples, 0.08-0.7 Hz zero-phase band-pass (order 2;
    a steeper filter rings at these low frequencies), resample to 10 Hz with a matching mask.
    A 2 s guard around artefacts is used because slow filters spread a movement further."""
    x = np.asarray(x, dtype=float)
    bad = np.asarray(bad_mask, bool) | ~np.isfinite(x)
    centred = np.where(bad, 0.0, x - np.median(x[~bad]))
    sos = butter(2, RESP_BAND, btype="bandpass", fs=fs, output="sos")
    y = sosfiltfilt(sos, centred)
    guard = int(2.0 * fs)
    bad_g = binary_dilation(bad, iterations=guard) if bad.any() else bad
    return resample_with_mask(y, bad_g, fs, RESP_FS)

def resp_score_curve(seg, valid, fs_r=RESP_FS):
    """Spectral harmonic sum (3 harmonics) per candidate rate + raw ACF at each period:
    the same idea as for the heart (Part 3, Section 1), on the breathing time scale."""
    seg_d = np.where(valid, seg - np.mean(seg[valid]), 0.0)
    max_lag = int(np.ceil(60 / RESP_LIMITS_RPM[0] * fs_r)) + 2
    acf = masked_acf(seg_d, valid, max_lag)
    raw = np.interp(60.0 / RPM_GRID * fs_r, np.arange(len(acf)), np.nan_to_num(acf, nan=0.0))
    nfft = next_fast_len(8 * len(seg))
    psd = np.abs(rfft(seg_d * np.hanning(len(seg)), nfft)) ** 2
    f_rpm = np.fft.rfftfreq(nfft, 1 / fs_r) * 60
    shs = sum(0.8 ** k * np.interp((k + 1) * RPM_GRID, f_rpm, psd, right=0.0) for k in range(RESP_SHS_HARMONICS))
    return (shs / shs.max() if shs.max() > 0 else shs), raw

def breath_peaks_rate(seg, valid, period_s, fs_r=RESP_FS):
    """Breath-by-breath step (like the AMPD peak detection in Li et al., guided by the period):
    peaks >= 60% of a period apart, intervals within +/-35% of the period and not crossing a gap,
    rate = 60 / median interval."""
    if not np.isfinite(period_s) or valid.sum() < 3 * period_s * fs_r:
        return np.nan, 0, np.array([], int)
    z = np.where(valid, robust_zscore(np.where(valid, seg, np.nan)), np.nan)      # bug 3: fill with the z-score minimum
    z = np.where(valid, z, np.nanmin(z))
    peaks, _ = sp.find_peaks(z, distance=max(1, int(0.6 * period_s * fs_r)), prominence=0.5)
    peaks = peaks[valid[peaks]]
    if len(peaks) < 2:
        return np.nan, 0, peaks
    iv = np.diff(peaks) / fs_r
    bad_cum = np.cumsum(~valid)
    acc = (bad_cum[peaks[1:]] == bad_cum[peaks[:-1]]) & (np.abs(iv - period_s) <= RESP_INTERVAL_TOLERANCE * period_s)
    rate = 60.0 / np.median(iv[acc]) if acc.sum() >= MIN_BREATHS else np.nan
    return rate, int(acc.sum()), peaks

def resp_starts(duration_s):
    return np.arange(0, duration_s - RESP_WINDOW_SECONDS + 1e-9, RESP_STEP_SECONDS)

def estimate_resp_rate(x, fs, qres):
    """Whole-night respiratory rate from the BCG: per 60-s window, SHS scores -> night-long
    tracking -> breath peaks guided by the tracked period. Uses the Part 2 quality mask and the
    separate rules: out-of-bed windows are not counted, artefact windows are rejected."""
    y, ybad = resp_signal_night(x, fs, qres["mask"] if USE_QUALITY_CONTROL else np.zeros(len(x), bool))
    max_art = RESP_MAX_ARTEFACT_FRACTION if USE_QUALITY_CONTROL else 1.0      # Part 3, Section 5.7 decision
    win = int(RESP_WINDOW_SECONDS * RESP_FS)
    starts = resp_starts(len(x) / fs)
    feats = window_quality_features(qres, starts, RESP_WINDOW_SECONDS, fs)
    scores = np.zeros((len(starts), len(RPM_GRID))); raws = np.zeros_like(scores)
    usable = np.zeros(len(starts), bool)

    for i, st in enumerate(starts):
        s = int(st * RESP_FS)
        seg, valid = y[s:s + win], ~ybad[s:s + win]
        if len(seg) == win and valid.mean() >= 0.6 and not feats.out_of_bed.iat[i] \
                and feats.frac_artefact.iat[i] <= max_art:
            usable[i] = True
            scores[i], raws[i] = resp_score_curve(seg, valid)
    tracked = track_hr_viterbi(scores, bpm_grid=RPM_GRID, scale=RESP_TRACK_SCALE_RPM)
    gi = np.clip(np.searchsorted(RPM_GRID, tracked), 0, len(RPM_GRID) - 1)
    rows = []
    for i, st in enumerate(starts):
        s = int(st * RESP_FS)
        rate, n_acc = (breath_peaks_rate(y[s:s + win], ~ybad[s:s + win], 60.0 / tracked[i])[:2]
                       if usable[i] else (np.nan, 0))
        rows.append({"start_seconds": st, "midpoint_seconds": st + RESP_WINDOW_SECONDS / 2, "quality_usable": usable[i],
                     "rr_tracked_rpm": tracked[i] if usable[i] else np.nan, "rr_rpm": rate,
                     "score": raws[i, gi[i]] if usable[i] else np.nan, "breaths": n_acc,
                     "out_of_bed": bool(feats.out_of_bed.iat[i]), "frac_artefact": feats.frac_artefact.iat[i],
                     "frac_weak": feats.frac_weak.iat[i]})
    res = pd.DataFrame(rows)
    res["agreement"] = (res.rr_rpm / res.rr_tracked_rpm - 1).abs()
    res["confident"] = res.rr_rpm.notna() & (res.score >= MIN_RESP_ACF) & (res.agreement <= RESP_AGREEMENT_TOLERANCE)
    res["status"] = np.select([res.out_of_bed, ~res.quality_usable, res.rr_rpm.isna(),
                               res.agreement > RESP_AGREEMENT_TOLERANCE, res.score < MIN_RESP_ACF],
                              ["Out of bed", "Rejected: movement / artefact", "No estimate: too few breaths",
                               "Rejected: peaks and tracked rate disagree", "Low breathing periodicity"], default="Confident")
    return res, y, ybad

def load_resp_reference(subject_key, date_key):
    """Chest-belt reference: same file format as the BCG (header, then first sample + Unix
    timestamp (ms) + fs = 20 Hz), in picofarad. Belt removed when out of bed (Li et al.)."""
    path = SLEEP_DATA_DIR / subject_key / "Reference" / "resp" / f"{subject_key}_{date_key}_resp.csv"
    belt, meta = load_bcg(subject_key, date_key, "resp")
    return np.asarray(belt, dtype=float), meta

def belt_rate_zero_crossing(seg, valid, fs_r=RESP_FS, min_breath_s=1.5):
    """Fix 1.2: reference breathing rate from the belt alone: count upward crossings (with hysteresis)."""
    y = seg - np.median(seg[valid]); thr = 0.1 * np.std(y[valid])
    ups, armed = [], False
    for i in range(1, len(y)):
        if not (valid[i] and valid[i - 1]):
            armed = False; continue
        if y[i] < -thr:
            armed = True
        elif armed and y[i] > thr:
            if not ups or (i - ups[-1]) / fs_r >= min_breath_s:
                ups.append(i)
            armed = False
    return 60.0 * (len(ups) - 1) / ((ups[-1] - ups[0]) / fs_r) if len(ups) >= 3 else np.nan

def reference_resp_windows(belt, belt_meta, bcg_meta, starts, lag_s=0.0, drift_s_per_s=0.0):
    """Reference rate per BCG window from the belt (same breathing pipeline: band-pass, tracked
    period, breath peaks). Quality per window: belt worn (not flat), finite, clear breathing.
    Belt clock: the lag between BCG and belt changes linearly over the night,
    lag(t) = lag_s + drift_s_per_s * t (t = BCG time of the window centre); a positive lag means
    the belt sample that belongs to BCG time t sits at t - lag (Part 4, Section 2).
    Returns DataFrame with reference_rr_rpm (NaN when the reference is poor) and its status,
    plus (belt breathing signal, its bad mask, header offset = belt t=0 in BCG time)."""
    fs_b = float(belt_meta["fs"])
    offset = (float(belt_meta["timestamp"]) - float(bcg_meta["timestamp"])) / 1000.0   # belt t=0 in BCG time (header clocks)
    ok = np.isfinite(belt)
    flat = pd.Series(np.where(ok, belt, np.nan)).rolling(int(5 * fs_b), center=True, min_periods=1).std().fillna(0).to_numpy() < REF_BELT_FLAT_SD
    bad = ~ok | flat
    y, ybad = resp_signal_night(belt, fs_b, bad)
    win = int(RESP_WINDOW_SECONDS * RESP_FS)
    rows = []
    for st in starts:
        lag = lag_s + drift_s_per_s * (st + RESP_WINDOW_SECONDS / 2)
        s = int(round((st - offset - lag) * RESP_FS))
        if s < 0 or s + win > len(y):
            rows.append({"reference_rr_rpm": np.nan, "reference_status": "Reference: no belt data"}); continue
        seg, valid = y[s:s + win], ~ybad[s:s + win]
        if valid.mean() < 0.8:
            rows.append({"reference_rr_rpm": np.nan, "reference_status": "Reference: belt not worn / missing"}); continue
        rate = belt_rate_zero_crossing(seg, valid)                      # fix 1.2: a separate, simple method
        shs, raw = resp_score_curve(seg, valid)
        if not np.isfinite(rate):
            rows.append({"reference_rr_rpm": np.nan, "reference_status": "Reference: no breaths found"}); continue
        rows.append({"reference_rr_rpm": rate, "reference_status": "Reference OK",
                     "regular_breathing": raw[np.argmax(shs)] >= 0.5})       # fix 1.2: kept as a label, not dropped
    return pd.DataFrame(rows), (y, ybad, offset)


# Belt clock functions
def resp_clock_stretches(y_bcg, bad_bcg, y_belt, bad_belt, header_offset):
    """Lag between BCG and belt per 10-min stretch: normalised cross-correlation of the two 10-Hz
    breathing signals, searched over ±RESP_CLOCK_SEARCH_S. The absolute value is used because
    pressure (BCG) and chest expansion (belt) can have opposite sign (it differs between nights).
    Returns one row per stretch: t (stretch centre, BCG s), lag (s), peak (|r|) and z (how far
    the peak stands above the other lags, robust z-score)."""
    sh = int(round(header_offset * RESP_FS))
    B = np.zeros(len(y_bcg)); Bb = np.ones(len(y_bcg), bool)                 # belt on the BCG time axis
    lo, hi = max(0, sh), min(len(y_bcg), sh + len(y_belt))
    if hi > lo:
        B[lo:hi] = y_belt[lo - sh:hi - sh]; Bb[lo:hi] = bad_belt[lo - sh:hi - sh]
    a = np.where(bad_bcg, 0.0, y_bcg); b = np.where(Bb, 0.0, B)
    seg, step, L = int(RESP_CLOCK_STRETCH_S * RESP_FS), int(RESP_CLOCK_STEP_S * RESP_FS), int(RESP_CLOCK_SEARCH_S * RESP_FS)
    rows = []
    for st in range(0, len(a) - seg, step):
        aa = a[st:st + seg]; bl = max(0, st - L); bb = b[bl:min(len(b), st + seg + L)]
        if (aa != 0).mean() < 0.6 or (b[st:st + seg] != 0).mean() < 0.6 or len(bb) <= seg:
            continue                                                      # too little signal in BCG or belt
        nfft = next_fast_len(len(bb) + seg)
        cc = irfft(np.conj(rfft(aa, nfft)) * rfft(bb, nfft), nfft)[:len(bb) - seg + 1]
        norm = np.linalg.norm(aa) * np.sqrt(np.convolve(bb ** 2, np.ones(seg), "valid")) + 1e-12
        A = np.abs(cc / norm[:len(cc)])
        lags = (st - (bl + np.arange(len(A)))) / RESP_FS                     # BCG sample st+n <-> belt sample bl+n+j
        k = int(np.argmax(A))
        z = (A[k] - np.median(A)) / (1.4826 * np.median(np.abs(A - np.median(A))) + 1e-12)
        rows.append((st / RESP_FS + RESP_CLOCK_STRETCH_S / 2, lags[k], float(A[k]), float(z)))
    return pd.DataFrame(rows, columns=["t", "lag", "peak", "z"])

def fit_resp_clock(stretches):
    """Offset and drift of the belt clock for one night, lag(t) = offset + drift * t.
    1. candidates: stretches with a clear peak (z >= RESP_CLOCK_MIN_Z) inside the search range;
    2. Theil-Sen line through the candidates (robust to a few chance peaks);
    3. locked: candidates within RESP_CLOCK_TOLERANCE_S of that line (the others are chance peaks);
    4. >= 3 locked stretches over >= 2 h: Theil-Sen line through the locked stretches only.
    Otherwise the fallback (median of the tuning nights) is used, as for the Polar clock."""
    from scipy.stats import theilslopes
    cand = stretches[(stretches.z >= RESP_CLOCK_MIN_Z) & (stretches.lag.abs() <= RESP_CLOCK_MAX_OFFSET_S)]
    lk = cand.iloc[0:0]
    if len(cand) >= RESP_CLOCK_MIN_STRETCHES:
        d0, o0, _, _ = theilslopes(cand.lag, cand.t)
        lk = cand[(cand.lag - (o0 + d0 * cand.t)).abs() <= RESP_CLOCK_TOLERANCE_S]
    locked = len(lk) >= RESP_CLOCK_MIN_STRETCHES and (lk.t.max() - lk.t.min()) >= RESP_CLOCK_MIN_SPAN_S
    if locked:
        drift, offset, _, _ = theilslopes(lk.lag, lk.t)
    else:
        offset, drift = RESP_CLOCK_FALLBACK
    return {"offset_s": float(offset), "drift_s_per_s": float(drift), "locked": bool(locked),
            "n_locked": int(len(lk)), "n_stretches": int(len(stretches)), "locked_t": lk.t.to_numpy()}

# Run one night
def run_resp_night(subject_key, date_key):
    bcg_path = SLEEP_DATA_DIR / subject_key / "BCG" / f"{subject_key}_{date_key}_BCG.csv"
    x, meta = load_bcg(subject_key, date_key)
    x = np.asarray(x, dtype=float); fs = float(meta["fs"])
    qres = compute_quality(x, fs)
    res, y, ybad = estimate_resp_rate(x, fs, qres)
    belt, belt_meta = load_resp_reference(subject_key, date_key)
    _, (yb, ybb, offset) = reference_resp_windows(belt, belt_meta, meta, np.array([0.0]))   # belt signal + header offset
    stretches = resp_clock_stretches(y, ybad, yb, ybb, offset)     # lag per 10-min stretch
    clock = fit_resp_clock(stretches)                               # offset + drift (or fallback)
    ref, _ = reference_resp_windows(belt, belt_meta, meta, res.start_seconds.to_numpy(),
                                    lag_s=clock["offset_s"], drift_s_per_s=clock["drift_s_per_s"])
    res = pd.concat([res, ref], axis=1)
    return {"res": res, "x": x, "fs": fs, "quality": qres, "y": y, "ybad": ybad, "belt": (yb, ybb, offset),
            "clock": clock, "clock_stretches": stretches, "meta": meta}

# New function for respiratory rate (different from Google Colab Notebook):
def resp_night_table(x, fs, meta, qres, subject_key, date_key):
    """Respiratory rate, belt reference and belt clock of one night, as one window table."""
    res, y, ybad = estimate_resp_rate(x, fs, qres)
    belt, belt_meta = load_resp_reference(subject_key, date_key)
    _, (yb, ybb, offset) = reference_resp_windows(belt, belt_meta, meta, np.array([0.0]))
    clock = fit_resp_clock(resp_clock_stretches(y, ybad, yb, ybb, offset))
    ref, _ = reference_resp_windows(belt, belt_meta, meta, res.start_seconds.to_numpy(),
                                    lag_s=clock["offset_s"], drift_s_per_s=clock["drift_s_per_s"])
    res["rr_rpm_fs140"] = res.rr_rpm                                      # fix 1.7: the rate as recorded
    if CORRECT_BCG_RATE:
        res["rr_rpm"] = res.rr_rpm * (1 + clock["drift_s_per_s"])
    return pd.concat([res, ref], axis=1).assign(subject=subject_key, date=date_key, lag_s=clock["offset_s"],
                                                drift_s_per_h=clock["drift_s_per_s"] * 3600, clock_locked=clock["locked"])