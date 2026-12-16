"""cache.py: keys, folders, config.json and per-night loading/saving for every cached stage."""
import ast, datetime, hashlib, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import config as cfg

CODE_VERSION = "2026-12-16a"     # change by hand for a change the code hash cannot see (e.g. a data file replaced)
CODE_DIR = Path(__file__).parent

HR_COMMON = ["HR_LIMITS_BPM", "BPM_GRID", "HR_WINDOW_SECONDS", "HR_STEP_SECONDS", "MAX_BAD_TIME_FRACTION",
             "TRACK_LAPLACE_SCALE_BPM", "TRACK_SCORE_WEIGHT", "AGREEMENT_TOLERANCE", "MIN_ACCEPTED_INTERVALS",
             "USE_QUALITY_CONTROL", "WAVELET_N_SCALES", "FILTER_EDGE_GUARD_SECONDS", "MAX_ARTEFACT_FRACTION"]
STAGES = {
    "quality":   {"files": ["bcg_io.py", "signal_utils.py", "quality.py"], "parents": [],
                  "settings": ["QUALITY_SETTINGS", "FILTER_EDGE_GUARD_SECONDS", "HR_WINDOW_SECONDS", "HR_STEP_SECONDS",
                               "OUT_OF_BED_FRACTION", "LI_CLEAN_STRETCH_SECONDS"]},  # removed LENIENT_MOVEMENT_FACTOR with fix 1.1
    "reference": {"files": ["reference.py"], "parents": [],
                  "settings": ["REFERENCE_TIMEZONE", "REF_LOCAL_BEATS", "REF_TOLERANCE", "REF_HR_COLUMN_TOLERANCE_BPM",
                               "REF_REMOVED_BEATS", "MIN_REFERENCE_BEATS", "REF_MIN_VALID_TIME_FRACTION", "REF_FLAGS_USED",
                               "REF_FLAG_NAMES", "HR_LIMITS_BPM", "HR_WINDOW_SECONDS"]},
    "alignment": {"files": ["clock.py"], "parents": ["quality", "reference"],
                  "settings": ["ALIGN_SEGMENT_SECONDS", "ALIGN_STEP_SECONDS", "ALIGN_MAX_LAG_SECONDS", "ALIGN_DRIFT_GRID_S_PER_H",
                               "ALIGN_MIN_PEAK_Z", "ALIGN_LOCK_TOLERANCE_S", "ALIGN_MAX_OFFSET_SECONDS",
                               "ALIGN_MIN_LOCKED_STRETCHES", "ALIGN_MIN_SPAN_SECONDS", "USE_QUALITY_CONTROL", "ALIGN_MAX_SLOPE_UNCERTAINTY_S_PER_H"]}, # fix 1.8(added max slope uncertainty): Stricter clock, clock alignment was fragile and fitted on the test nights
    "hilbert":   {"files": ["hr_common.py", "hilbert.py"], "parents": ["quality"],
                  "settings": HR_COMMON + ["HIL_PASSBAND", "HIL_FRONTEND", "HIL_FILTER_ORDER", "HIL_SMOOTHING_SECONDS",
                               "HIL_ENVELOPE_FS", "HIL_HPS_HARMONICS", "HIL_SCORE", "HIL_WHITEN_HALF_WIDTH_BPM",
                               "HIL_TRACK_WEIGHT", "HIL_PEAK_DISTANCE_FRACTION", "HIL_INTERVAL_TOLERANCE", "MIN_ACF_SCORE"]},
    "peaks":     {"files": ["hr_common.py", "peaks.py"], "parents": ["quality"],
                  "settings": HR_COMMON + ["PK_PASSBAND", "PK_MIN_DISTANCE_S", "PK_PROMINENCE_MAD", "PK_MIN_INTERVALS",
                               "PK_DISTANCE_MODE", "PK_ADAPTIVE_FRACTION", "PK_ADAPTIVE_PASSES", "PK_ADAPTIVE_HALF_WINDOWS",
                               "PK_DISTANCE_LIMITS_S"]},
    "fused":     {"files": ["hr_common.py", "fused.py"], "parents": ["quality"],
                  "settings": HR_COMMON + ["BRU_COMBINED_BANDS", "BRU_FRONTEND", "BRU_FS", "BRU_STEP_SECONDS",
                               "BRU_LOCAL_TOLERANCE", "MIN_BRU_CONSISTENCY", "BRU_ESTIMATORS", "BRU_TRACK_WEIGHT"]},
    "nights":    {"files": ["pipeline.py"], "parents": ["quality", "reference", "alignment", "hilbert", "peaks", "fused"],
                  "settings": ["RUN_NO_QC_COMPARISON", "MAX_ARTEFACT_FRACTION", "USE_QUALITY_CONTROL", "PK_DISTANCE_MODE",
                               "HR_WINDOW_SECONDS"]}, # Removed LENIENT_MOVEMENT_FACTOR with fix 1.1
    "resp":      {"files": ["resp_methods.py"], "parents": ["quality"],
                  "settings": ["RESP_BAND", "RESP_LIMITS_RPM", "RPM_GRID", "RESP_FS", "RESP_WINDOW_SECONDS", "RESP_STEP_SECONDS",
                               "RESP_TRACK_SCALE_RPM", "RESP_SHS_HARMONICS", "RESP_INTERVAL_TOLERANCE", "MIN_BREATHS",
                               "MIN_RESP_ACF", "RESP_AGREEMENT_TOLERANCE", "RESP_MAX_ARTEFACT_FRACTION", "REF_BELT_FLAT_SD",
                               "RESP_CLOCK_STRETCH_S", "RESP_CLOCK_STEP_S", "RESP_CLOCK_SEARCH_S", "RESP_CLOCK_MIN_Z",
                               "RESP_CLOCK_MAX_OFFSET_S", "RESP_CLOCK_TOLERANCE_S", "RESP_CLOCK_MIN_STRETCHES",
                            "RESP_CLOCK_MIN_SPAN_S", "RESP_CLOCK_FALLBACK", "USE_QUALITY_CONTROL", "CORRECT_BCG_RATE"]} # Fix 1.7: clock drift is a BCG sampling-rate error
}
# Used only when results are loaded or evaluated, or when nights are listed: not part of any key
NOT_IN_KEYS = {"REFERENCE_OFFSET_S", "REFERENCE_DRIFT_S_PER_H", "USE_CLOCK_ADAPTATION", "HIL_LOCK_CHECK", "HIL_LOCK_RATIO",
               "HIL_LOCK_HALF_WINDOWS", "HIL_LOCK_MIN_PAIRS", "EXCLUDED_NIGHTS", "QUICK_NIGHTS", "TUNE_SUBJECTS",
               "TEST_SUBJECTS", "RESP_TUNE_SUBJECTS", "RESP_TEST_SUBJECTS", "FINAL_SETTINGS", "USE_SAVED_QUALITY", "CORRECT_BCG_RATE"} # Fix 1.7: clock drift is a BCG sampling-rate error
PATH_NAMES = {"CODE_DIR", "BASE_DIR", "SLEEP_DIR", "SLEEP_DATA_DIR", "SLEEP_INFO_DIR", "ECG_DIR",
              "CACHE_DIR", "NPY_DIR", "LOCAL_NPY_DIR", "RESULTS_DIR", "V51_RESULTS_DIR"}


def _plain(v):
    return v.tolist() if isinstance(v, np.ndarray) else v

def _code_hash(files):
    """Hash of the code itself: comments and blank lines do not count, docstrings and code do."""
    h = hashlib.md5()
    for f in files:
        h.update(ast.dump(ast.parse((CODE_DIR / f).read_text())).encode())
    return h.hexdigest()[:12]

def stage_config(stage):
    s = STAGES[stage]
    return {"stage": stage, "code_version": CODE_VERSION, "code_hash": _code_hash(s["files"]),
            "settings": {k: _plain(getattr(cfg, k)) for k in s["settings"]},
            "parents": {p: stage_key(p) for p in s["parents"]}}

def stage_key(stage):
    return hashlib.md5(json.dumps(stage_config(stage), sort_keys=True, default=str).encode()).hexdigest()[:8]

def stage_dir(stage):
    """Folder of this stage for the current code and settings; writes config.json the first time."""
    d = cfg.CACHE_DIR / f"{stage}_{stage_key(stage)}"
    if not d.exists():
        d.mkdir(exist_ok=True)        # only inside Cache; config.py checks that Cache exists
        conf = {**stage_config(stage), "created": datetime.datetime.now().isoformat(timespec="seconds")}
        (d / "config.json").write_text(json.dumps(conf, indent=2, default=str))
    return d

def cached_night(stage, subject, date, compute, variant=""):
    """This night's result for this stage: loaded if cached, else computed and saved."""
    path = stage_dir(stage) / f"{subject}_{date}{'_' + variant if variant else ''}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    result = compute()
    tmp = path.with_suffix(f".{np.random.randint(1e9)}.tmp")
    pd.to_pickle(result, tmp); tmp.replace(path)        # a crash never leaves a half-written file
    return result

def set_setting(name, value):
    """Change one setting everywhere (config and every module that imported it), e.g. in a tuning run."""
    setattr(cfg, name, value)
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if f and Path(f).parent == CODE_DIR and hasattr(m, name):
            setattr(m, name, value)

def check_stage_settings():
    """Warn when a stage's code uses a config setting that its key does not list."""
    names = {n for n in dir(cfg) if n.isupper()} - PATH_NAMES - NOT_IN_KEYS
    for stage, s in STAGES.items():
        used = set()
        for f in s["files"]:
            used |= set(re.findall(r"\b[A-Z][A-Z0-9_]+\b", (CODE_DIR / f).read_text())) & names
        missing = sorted(used - set(s["settings"]))
        if missing:
            print(f"{stage}: used but not in its key: {missing}")

def list_caches():
    """One row per cache folder: what it is, when it was made, how many nights it holds, whether it is current."""
    rows = []
    for d in sorted(cfg.CACHE_DIR.iterdir()):
        if (d / "config.json").exists():
            c = json.loads((d / "config.json").read_text())
            rows.append({"folder": d.name, "stage": c["stage"], "created": c.get("created"),
                         "code_version": c["code_version"], "nights": len(list(d.glob("*.pkl"))),
                         "current": d.name == f"{c['stage']}_{stage_key(c['stage'])}" if c["stage"] in STAGES else False})
    return pd.DataFrame(rows)

def archive_old_folders():
    """Rename every folder that is no longer current to <name>_old (delete them by hand after comparing)."""
    for _, r in list_caches().iterrows():
        if not r.current and not r.folder.endswith("_old"):
            (cfg.CACHE_DIR / r.folder).rename(cfg.CACHE_DIR / (r.folder + "_old"))