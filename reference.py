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

def correct_rr_segment(rr, t_end):
    """Beat-by-beat correction of one continuous stretch of RR intervals.

    rr[i] is the interval that ENDS at beat time t_end[i]. Every interval is compared with the
    local median m (15 surrounding in-range beats). Only what can be explained exactly is corrected;
    the rest is left out. Checks, in this order:
      normal        |rr - m| <= 20% m                                   -> kept
      extra beat    rr and the next interval are both short and together
                    ~ one normal interval (|rr + rr_next - m| <= 20% m) -> MERGED into one interval
                    (a false detection split one beat in two)
      ectopic pair  short interval followed by a long one, together ~ 2 m
                    (premature beat + compensatory pause)              -> SPLIT evenly into two
                    intervals; the sinus rhythm continues, so the beat timing is preserved
      missed beat   rr ~ k m (k = 2 or 3, within 20% m)                -> SPLIT into k intervals
                    (an R-peak was not detected, so k intervals were reported as one)
      otherwise     artefact / unexplained                             -> removed (or interpolated)
    Returns one row per output beat: time, RR, action."""
    in_range = np.where((rr >= 60 / HR_LIMITS_BPM[1]) & (rr <= 60 / HR_LIMITS_BPM[0]), rr, np.nan)
    m_all = pd.Series(in_range).rolling(REF_LOCAL_BEATS, center=True, min_periods=3).median()
    m_all = m_all.ffill().bfill().fillna(np.nanmedian(in_range) if np.isfinite(in_range).any() else 1.0).to_numpy()
    tol = REF_TOLERANCE
    out_t, out_rr, out_act = [], [], []
    i, n = 0, len(rr)
    while i < n:
        r, m = rr[i], m_all[i]
        nxt = rr[i + 1] if i + 1 < n else np.nan
        if abs(r - m) <= tol * m:
            out_t.append(t_end[i]); out_rr.append(r); out_act.append("original"); i += 1; continue
        if r < (1 - tol) * m and np.isfinite(nxt) and nxt < (1 - tol) * m and abs(r + nxt - m) <= tol * m:
            out_t.append(t_end[i + 1]); out_rr.append(r + nxt); out_act.append("extra_beat_corrected"); i += 2; continue
        if r < (1 - tol) * m and np.isfinite(nxt) and nxt > (1 + tol) * m and abs(r + nxt - 2 * m) <= tol * m:
            half = (r + nxt) / 2
            out_t += [t_end[i + 1] - half, t_end[i + 1]]; out_rr += [half, half]
            out_act += ["ectopic_pair_corrected"] * 2; i += 2; continue
        k = int(round(r / m))
        if k in (2, 3) and abs(r - k * m) <= tol * m:
            part = r / k
            out_t += [t_end[i] - r + (j + 1) * part for j in range(k)]; out_rr += [part] * k
            out_act += ["missed_beat_corrected"] * k; i += 1; continue
        if REF_REMOVED_BEATS == "interpolate":
            out_t.append(t_end[i]); out_rr.append(m); out_act.append("interpolated")
        else:
            out_t.append(t_end[i]); out_rr.append(r); out_act.append("removed_artefact")
        i += 1
    return pd.DataFrame({"time_seconds": out_t, "rr_seconds": out_rr, "action": out_act})

# Window reference: median HR of the valid beats in each 30-s window, if the window holds enough valid beats.
def reference_windows(beats, starts, window_seconds=HR_WINDOW_SECONDS, lag_seconds=0.0):
    """Reference HR per window: median of the VALID beats (original or corrected).
    The window decision looks at what is LEFT, not at what was removed: it is usable if it holds
    >= MIN_REFERENCE_BEATS valid beats and those beats cover >= REF_MIN_VALID_TIME_FRACTION of the
    window (sum of their RR intervals). One outlier or one short gap therefore never costs the window."""
    b = beats.sort_values("time_seconds")
    t_all = b.time_seconds.to_numpy() + lag_seconds
    ok_all = b.ref_ok.to_numpy()
    t_ok, hr_ok, rr_ok = t_all[ok_all], b.hr_bpm.to_numpy()[ok_all], b.rr_seconds.to_numpy()[ok_all]
    n_win = len(starts)
    hr = np.full(n_win, np.nan); status = np.empty(n_win, dtype=object)
    frac = np.full(n_win, np.nan); covered = np.zeros(n_win)
    lo_a, hi_a = np.searchsorted(t_all, starts), np.searchsorted(t_all, starts + window_seconds)
    lo, hi = np.searchsorted(t_ok, starts), np.searchsorted(t_ok, starts + window_seconds)
    for i, (a, e) in enumerate(zip(lo, hi)):
        n_all = hi_a[i] - lo_a[i]
        frac[i] = 1 - ok_all[lo_a[i]:hi_a[i]].mean() if n_all else np.nan
        # time covered by valid beats: each interval [t - rr, t], clipped to the window
        if e > a:
            seg_start = np.maximum(t_ok[a:e] - rr_ok[a:e], starts[i])
            covered[i] = np.clip(t_ok[a:e] - seg_start, 0, None).sum() / window_seconds
        if n_all == 0:
            status[i] = "Reference: no beats"; continue
        if e - a < MIN_REFERENCE_BEATS:
            status[i] = "Reference: too few valid beats"; continue
        if covered[i] < REF_MIN_VALID_TIME_FRACTION:
            status[i] = f"Reference: valid beats cover < {100 * REF_MIN_VALID_TIME_FRACTION:.0f}% of window"; continue
        hr[i] = np.median(hr_ok[a:e]); status[i] = "Reference OK"
    return pd.DataFrame({"reference_hr_bpm": hr, "reference_status": status,
                         "reference_flagged_fraction": frac, "reference_valid_time_fraction": covered})

def reference_per_window(beats, starts, window_seconds=HR_WINDOW_SECONDS, lag_seconds=0.0):
    """Reference HR per window; NaN for poor reference windows (excluded from evaluation)."""
    return reference_windows(beats, starts, window_seconds, lag_seconds).reference_hr_bpm.to_numpy()

"""Expected outcome:On the 42 HR nights, 98.4% of the beats are kept unchanged,
 0.4% are corrected (missed, extra or ectopic) and about 1.2% are left out.
Polar's own HR column sometimes disagrees with 60/RR by more than 5 bpm.
That is reported, not used. Periodic gaps of a few seconds are a known 
property of this dataset (Li et al., 2024)."""
def prepare_reference_beats(table, bcg_metadata, timezone=REFERENCE_TIMEZONE, correct=True):
    """Polar RR file -> one row per (corrected) beat, with a sub-second beat time and its action.

    Beat times: the RR file has 1-s timestamps. Inside each continuous stretch the beat times
    are rebuilt as a cumulative sum of the RR intervals, anchored to the timestamps. A jump
    between timestamps and RR sum (> 1.5 s) starts a new stretch: that part of the recording
    has no beats and is simply skipped.

    Then every beat is checked against the local median (correct_rr_segment): missed beats are
    split, extra beats merged, ectopic pairs split evenly, and only unexplained beats are removed.
    A single bad beat therefore costs one beat, not a whole window.
    Columns: time_seconds, rr_seconds, hr_bpm, hr_column, action, one boolean column per action
    (REF_FLAG_NAMES) and ref_ok (valid reference beat: original, corrected or interpolated)."""
    # 0. Load reference file
    ref = table.copy()
    ref.columns = [str(c).strip() for c in ref.columns]
    if "Timestamp" not in ref.columns:            # file loaded with header=None
        ref.columns = ref.iloc[0].astype(str).str.strip().tolist()
        ref = ref.iloc[1:]
    # 1. Time axis
    times = pd.to_datetime(ref["Timestamp"], format="%Y/%m/%d %H:%M:%S", errors="coerce")
    times = times.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    bcg_start = pd.to_datetime(float(bcg_metadata["timestamp"]), unit="ms", utc=True)
    raw = pd.DataFrame({
        "stamp_seconds": (times - bcg_start).dt.total_seconds().to_numpy(),
        "rr_seconds": pd.to_numeric(ref["RR Interval in seconds"], errors="coerce").to_numpy(),
        "hr_column": pd.to_numeric(ref.get("Heart Rate"), errors="coerce").to_numpy()
                     if "Heart Rate" in ref.columns else np.nan})
    raw = raw.dropna(subset=["stamp_seconds", "rr_seconds"]).reset_index(drop=True)
    raw = raw[raw.rr_seconds > 0].reset_index(drop=True)

    dup = (raw.stamp_seconds.diff() < 0).to_numpy() # FIX 1.4: keep repeated (timestamp, RR) rows: real beats
    dropped = raw[dup]
    raw = raw[~dup].reset_index(drop=True)
    # 2. Gap
    cs = np.cumsum(raw.rr_seconds.to_numpy())
    stamp = raw.stamp_seconds.to_numpy()
    jump = np.abs(np.diff(stamp) - np.diff(cs)) > 1.5          # timestamps and RR disagree -> gap
    seg = np.r_[0, np.cumsum(jump)]
    beat_time = np.empty(len(raw))
    for sgm in np.unique(seg):
        k = seg == sgm
        beat_time[k] = cs[k] + np.median(stamp[k] + 0.5 - cs[k])    # +0.5: timestamps are floored
    raw["time_seconds"] = beat_time
    parts = []
    for sgm in np.unique(seg):
        k = seg == sgm
        if correct:
            part = correct_rr_segment(raw.rr_seconds.to_numpy()[k], beat_time[k])
        else:            # uncorrected reference (Part 2, Section 4 and Part 3, Section 5.1 compare both)
            part = pd.DataFrame({"time_seconds": beat_time[k], "rr_seconds": raw.rr_seconds.to_numpy()[k], "action": "original"})
        # Polar's HR column, carried over to beats that keep their original time
        col = pd.Series(raw.hr_column.to_numpy()[k], index=np.round(beat_time[k], 6))
        part["hr_column"] = col.reindex(np.round(part.time_seconds.to_numpy(), 6)).to_numpy()
        part["segment"] = sgm
        parts.append(part)
    beats = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["time_seconds", "rr_seconds", "action", "hr_column", "segment"])
    # 3. Duplicates ad backward timestamp are removed
    if len(dropped):                                            # keep duplicates visible in the summary
        beats = pd.concat([beats, pd.DataFrame({"time_seconds": dropped.stamp_seconds.to_numpy() + 0.5,
                                                "rr_seconds": dropped.rr_seconds.to_numpy(),
                                                "action": "duplicate_or_backwards",
                                                "hr_column": dropped.hr_column.to_numpy(), "segment": -1})],
                          ignore_index=True)
    beats["hr_bpm"] = 60 / beats.rr_seconds.astype(float)
    # 4. Beat-by-beat correction
    for f in REF_FLAG_NAMES:
        beats[f] = (beats.action == f).to_numpy()
    beats["hr_column_mismatch"] = ((beats.hr_column - beats.hr_bpm).abs() > REF_HR_COLUMN_TOLERANCE_BPM).fillna(False).to_numpy()
    beats["ref_ok"] = ~beats.action.isin(REF_FLAGS_USED).to_numpy()
    beats = beats.sort_values("time_seconds", kind="stable").reset_index(drop=True)
    return beats, bcg_start