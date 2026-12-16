"""pipeline.py: one night through every cached stage, and loading the results of many nights."""
import numpy as np
import pandas as pd
from config import *
from cache import cached_night, stage_dir
from bcg_io import load_bcg, load_bcg_meta, load_rr_table, night_pools
from quality import compute_quality, window_quality_features, bed_and_movement_metrics
from reference import prepare_reference_beats
from clock import beat_locked_alignment, night_reference_lag, apply_reference_lag
from hr_common import add_quality
from hilbert import estimate_hr_hilbert
from peaks import estimate_hr_peaks
from fused import estimate_hr_bruser
from resp_methods import resp_night_table

HEAVY_ALIGN_COLUMNS = ("mean_beat", "sd_beat", "lag_axis", "z_curve")   # not stored (as in save_alignment)


class Night:
    """One night. The BCG is read only when a stage actually has to be computed."""
    def __init__(self, s, d):
        self.s, self.d, self._x = s, d, None
        self.meta = load_bcg_meta(s, d)
        self.fs = float(self.meta["fs"])

    @property
    def x(self):
        if self._x is None:
            self._x = load_bcg(self.s, self.d)[0]
        return self._x


def bad_mask(q):
    return q["mask"] if USE_QUALITY_CONTROL else np.zeros(len(q["labels"]), bool)


def night_quality(n):
    def compute():
        q = compute_quality(n.x, n.fs)                       # fix 1.1: the final Part 2 settings (factor 5, buffered)
        return {k: q[k] for k in ("labels", "trace", "sqi", "empty_runs", "params")} | {"bed": bed_and_movement_metrics(q, n.fs)}
    q = cached_night("quality", n.s, n.d, compute)
    q["mask"] = (q["labels"] >= 1) & (q["labels"] <= 4)        # rebuilt, not stored
    return q


def night_reference(n):
    def compute():
        rr = load_rr_table(n.s, n.d)
        return {"beats": prepare_reference_beats(rr, n.meta)[0],
                "beats_raw": prepare_reference_beats(rr, n.meta, correct=False)[0]}
    return cached_night("reference", n.s, n.d, compute)


def night_alignment(n):
    """Clock offset and drift of one night (the cached save_alignment / load_alignment)."""
    def compute():
        table, off, slope, ok = beat_locked_alignment(n.x, n.fs, bad_mask(night_quality(n)), night_reference(n)["beats"])
        keep = [c for c in table.columns if c not in HEAVY_ALIGN_COLUMNS]
        return {"offset": off, "slope": slope, "ok": ok, "table": table[keep],
                "n_locked": int(table.locked.sum()) if "locked" in table else 0, "n_stretches": len(table),
                "drift_curve": table.attrs.get("drift_curve")}
    return cached_night("alignment", n.s, n.d, compute)


def night_windows(s, d):
    """All three HR methods and the reference on one night, as (windows, summary)."""
    def compute():
        n = Night(s, d)
        q = night_quality(n); bad = bad_mask(q)
        ref, a = night_reference(n), night_alignment(n)
        lag = night_reference_lag(a["offset"], a["slope"], a["ok"], use_own=own_clock or s in TUNE_SUBJECTS)   # fix 1.8

        def method(stage, estimator, mask, variant="", **kw):
            return cached_night(stage, s, d, lambda: estimator(n.x, n.fs, mask, **kw)[0], variant=variant)

        h = add_quality(method("hilbert", estimate_hr_hilbert, bad), q, n.fs)
        b = add_quality(method("fused", estimate_hr_bruser, bad), q, n.fs)
        p = add_quality(method("peaks", estimate_hr_peaks, bad), q, n.fs)
        p_fixed = p if PK_DISTANCE_MODE == "fixed" else add_quality(
            method("peaks", estimate_hr_peaks, bad, "fixed", distance_mode="fixed"), q, n.fs)
        no_qc = {}
        if RUN_NO_QC_COMPARISON:                                 # same methods, no mask, no window rule
            nomask = np.zeros(len(bad), bool)
            for key, stage, est in (("hil", "hilbert", estimate_hr_hilbert), ("bru", "fused", estimate_hr_bruser),
                                    ("pk", "peaks", estimate_hr_peaks)):
                no_qc[f"{key}_hr_noqc"] = method(stage, est, nomask, "noqc").hr_bpm.to_numpy()

        starts = h.start_seconds.to_numpy()
        feats = window_quality_features(q, starts, HR_WINDOW_SECONDS, n.fs)
        windows = pd.concat([pd.DataFrame({
            "subject": s, "date": d, "start_seconds": starts,
            "reference_hr_bpm": apply_reference_lag(h, ref["beats"], *lag),
            "reference_raw_hr_bpm": apply_reference_lag(h, ref["beats_raw"], *lag),
            "hil_hr": h.hr_bpm, "hil_score": h.score, "hil_agree": h.agreement, "hil_conf": h.confident,
            "bru_hr": b.hr_bpm, "bru_score": b.score, "bru_agree": b.agreement, "bru_conf": b.confident,
            "pk_hr": p.hr_bpm, "pk_conf": p.confident, "pk_fixed_hr": p_fixed.hr_bpm, "pk_fixed_conf": p_fixed.confident,
            **no_qc}), feats], axis=1)
        windows["out_of_bed"] = windows.out_of_bed.astype(bool)
        tab, bed = a["table"], q["bed"]
        summary = {"subject": s, "date": d, "hours": len(q["labels"]) / n.fs / 3600,
                   "aligned": a["ok"], "lag_s": lag[0], "drift_s_per_h": lag[1] * 3600,
                   "cardiac_snr_db": tab.cardiac_snr_db.median() if not tab.empty else np.nan,
                   "median_heart_sqi": float(np.nanmedian(feats.heart_sqi)),
                   "time_in_bed_h": bed.time_in_bed_h, "bed_exits": bed.bed_exits_over_1min,
                   "movements_per_h_in_bed": bed.movement_events_per_h_in_bed}
        return windows, summary
    return cached_night("nights", s, d, compute)


def night_resp(s, d):
    """One belt night (cached)."""
    def compute():
        n = Night(s, d)
        q = compute_quality(n.x, n.fs)          # v51 used the default mask for RR
        return resp_night_table(n.x, n.fs, n.meta, q, s, d)
    return cached_night("resp", s, d, compute)


def apply_clock_alignment(windows, summary, own_clock=True):
    """Recompute the reference of every night with its offset and drift (cached alignment + reference)."""
    windows, summary = windows.copy(), summary.copy()
    for (s, d), idx in windows.groupby(["subject", "date"]).groups.items():
        n = Night(s, d)
        ref, a = night_reference(n), night_alignment(n)
        lag = night_reference_lag(a["offset"], a["slope"], a["ok"])   # fix 1.8: use_own=own_clock or s in TUNE_SUBJECTS
        w = windows.loc[idx]
        windows.loc[idx, "reference_hr_bpm"] = apply_reference_lag(w, ref["beats"], *lag)
        windows.loc[idx, "reference_raw_hr_bpm"] = apply_reference_lag(w, ref["beats_raw"], *lag)
        # Fix 1.7: clock drift is a BCG sampling-rate error, so it affects the HR columns too (not just the reference)
        # Rate correction of the HR columns
        for c in [c for c in windows.columns if c.endswith("_hr") or c.endswith("_hr_noqc")]:
            if c + "_fs140" not in windows:
                windows[c + "_fs140"] = windows[c]
            windows.loc[idx, c] = windows.loc[idx, c + "_fs140"] * ((1 + lag[1]) if CORRECT_BCG_RATE else 1)
        # End fix 1.7
        m = (summary.subject == s) & (summary.date == d)
        summary.loc[m, "aligned"] = a["ok"]; summary.loc[m, "lag_s"] = lag[0]; summary.loc[m, "drift_s_per_h"] = lag[1] * 3600
    return windows, summary


def _cached_files(stage, pool, subjects, script):
    folder, wanted = stage_dir(stage), set(subjects)
    files = [folder / f"{s}_{d}.pkl" for s, d in zip(pool.subject_key, pool.date_key) if s in wanted]
    found = [f for f in files if f.exists()]
    if len(found) < len(files):
        print(f"{len(files) - len(found)} night(s) not cached yet: run scripts/{script} first")
    return found


def load_hr_results(subjects):
    """Windows and summaries of the given subjects from the cache, with each night's clock applied."""
    hr_pool, _ = night_pools()
    parts = [pd.read_pickle(f) for f in _cached_files("nights", hr_pool, subjects, "run_hr_nights.py")]
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    windows = pd.concat([w for w, _ in parts], ignore_index=True)
    return apply_clock_alignment(windows, pd.DataFrame([sm for _, sm in parts]))


def load_resp_results(subjects):
    _, resp_pool = night_pools()
    files = _cached_files("resp", resp_pool, subjects, "run_resp_nights.py")
    if not files:
        return pd.DataFrame()
    r = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
    r["confident"] = r.confident.astype(bool); r["out_of_bed"] = r.out_of_bed.astype(bool)
    return r