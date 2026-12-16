"""config.py: all paths and all settings. Edited by hand only; restart the kernel after a change.
Values are the v51 values. Settings that v51 read from chosen_settings.json are still read from the
v51 file in Cache/hr_results_midterm, so the restructure reproduces v51 (fix 1.3 later: write them out)."""
import json
from pathlib import Path
import numpy as np

# Paths
# everything follows from where this file is (Thesis/thesis-bcg/config.py)
CODE_DIR = Path(__file__).resolve().parent             # .../Thesis/thesis-bcg
BASE_DIR = CODE_DIR.parent                              # .../Thesis
SLEEP_DIR = BASE_DIR / "dataset (ref long term natural sleep)"
SLEEP_DATA_DIR = SLEEP_DIR / "data"
SLEEP_INFO_DIR = SLEEP_DIR / "additional info"
CACHE_DIR = BASE_DIR / "Cache"                          # every stage folder
NPY_DIR = CACHE_DIR / "data_npy"                        # converted signals
RESULTS_DIR = CACHE_DIR / "results"                     # tuning_results.csv, failed-night logs
LOCAL_NPY_DIR = NPY_DIR                                  # on a laptop the converted signals are already local
V51_RESULTS_DIR = CACHE_DIR / "hr_results_midterm"      # the v51 results (only read)

for _name, _folder in {"Thesis": BASE_DIR, "sleep dataset": SLEEP_DATA_DIR, "Cache": CACHE_DIR}.items():
    assert _folder.exists(), f"{_name} folder not found: {_folder}"
NPY_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)                        # created inside Cache only

# Values v51 saved in chosen_settings.json (read only: fix 1.3 replaces this by constants)
_V51_SETTINGS_FILE = V51_RESULTS_DIR / "chosen_settings.json"
if _V51_SETTINGS_FILE.exists():
    FINAL_SETTINGS = json.loads(_V51_SETTINGS_FILE.read_text())
else:
    FINAL_SETTINGS = {}
    print(f"WARNING: {_V51_SETTINGS_FILE} not found: the DEFAULT settings are used, not your chosen ones. "
          "Download Cache/hr_results_midterm from Drive (after the Colab run has finished).")
USE_QUALITY_CONTROL = bool(FINAL_SETTINGS.get("use_quality_control", True))


""" Settings for the tuning and evalutation
All of the hyperparameters settings and why I use them 
are explained in the notebook in hyperparameter tables.
"""
### Quality control settings (In notebook:Part 2)
## 1. Window rules (Part 2, section 1)
FILTER_EDGE_GUARD_SECONDS = 0.5      # extra exclusion around every artefact before filtering
# Anaylsis window
HR_WINDOW_SECONDS = 30
HR_STEP_SECONDS = 15
HR_LIMITS_BPM = (40, 150)
# Window rules.
OUT_OF_BED_FRACTION = 0.50
MAX_ARTEFACT_FRACTION = 0.40
MAX_BAD_TIME_FRACTION = 0.50

## 2. Quality settings and labels (In notebook: Part 2, section 2)
QUALITY_SETTINGS = {
    # Movement: SD of the 2-15 Hz band (breathing removed), 2 s windows every 0.5 s
    "movement_band": (2.0, 15.0),
    "sd_window_s": 2.0,
    "sd_step_s": 0.5,
    "local_reference_min": 5.0,
    "movement_rule": "local_median",  # final: SD > factor x local median
    "movement_factor": 5.0,
    "li_n2": 6.0,                   # only for "li_mad"
    "movement_pre_s": 2.0,
    "movement_post_s": 3.0,
    # Saturation / dropout: sample level
    "clip_low": -32768, "clip_high": 32767,
    "clip_buffer_s": 1.0,           # only the clipped samples +/- 1 s
    "flatline_min_s": 0.25,         # identical consecutive values (stuck sensor / zeros)
    # Empty bed: raw SD (breathing = someone is in bed) vs. the whole-night median
    "empty_window_s": 5.0,
    "empty_ratio": 0.08,            # SD < 0.08 x in-bed median (Li et al.: SD < n1 x MED)
    "empty_min_s": 10.0,            # shorter quiet stretches (breath holds) are not "empty bed"
    # Empty-bed verification
    "breathing_band": (0.08, 0.7),
    "breathing_min_acf": 0.5,       # breathing periodicity above this -> "weak signal, in bed"
    "breathing_chunk_s": 60.0,      # checked per 60 s of each empty-bed stretch
    # Heart visibility SQI, computed on the 30-s HR windows
    "sqi_fs": 25.0,
    "sqi_envelope_smoothing_s": 0.15,
}

QUALITY_LABELS = {0: "good", 1: "clipping", 2: "flatline / missing", 3: "empty bed", 4: "movement",
                  5: "weak signal (in bed)"}
USE_SAVED_QUALITY = True
if USE_SAVED_QUALITY and FINAL_SETTINGS.get("quality") and FINAL_SETTINGS.get("quality_target_met"):
    QUALITY_SETTINGS.update(FINAL_SETTINGS["quality"])
LI_CLEAN_STRETCH_SECONDS = 300
# LENIENT_MOVEMENT_FACTOR = 10.0 # the v51 multi-night mask. Removed with fix 1.1

## 3.Quality control on reference (In notebook:Part 2, section 5)
REFERENCE_TIMEZONE = "Asia/Shanghai"
REF_LOCAL_BEATS = 15
REF_TOLERANCE = 0.20
REF_HR_COLUMN_TOLERANCE_BPM = 5.0      # Polar's own HR column vs 60/RR (reported only)
REF_REMOVED_BEATS = "skip"             # "skip": leave uncorrectable beats out (default) or "interpolate": replace them by the local median RR
MIN_REFERENCE_BEATS = 10
REF_MIN_VALID_TIME_FRACTION = 0.50
REF_FLAG_NAMES = ["missed_beat_corrected", "extra_beat_corrected", "ectopic_pair_corrected",
                  "removed_artefact", "interpolated", "duplicate_or_backwards", "hr_column_mismatch"]
# Beats that are NOT valid reference beats (all others are original or corrected beats):
REF_FLAGS_USED = ["removed_artefact", "duplicate_or_backwards"]


### HR estimation method
## 1. Hilbert method settings (In notebook:Part 3, section 1.1)
# General settings
BPM_GRID = np.arange(HR_LIMITS_BPM[0], HR_LIMITS_BPM[1] + 0.25, 0.5)

# Night-long tracking (both methods). A Laplace prior keeps small changes cheap but still allows the occasional fast HR rise (arousal); a Gaussian prior would smooth these away.
TRACK_LAPLACE_SCALE_BPM = 3.0
TRACK_SCORE_WEIGHT = 12.0            # weight of the periodicity score vs smoothness

# Confidence (both methods)
AGREEMENT_TOLERANCE = 0.05           # refined HR must agree with tracked HR within 5%
MIN_ACCEPTED_INTERVALS = 8

# Hilbert method
HIL_PASSBAND = tuple(FINAL_SETTINGS.get("hil_passband_v2", (0.7, 5.0)))
HIL_FRONTEND = FINAL_SETTINGS.get("hil_frontend_v2", "butter")           # "butter" (final); "wavelet" = tested, not adopted
HIL_FILTER_ORDER = 4
HIL_SMOOTHING_SECONDS = 0.20
HIL_ENVELOPE_FS = 50.0
HIL_HPS_HARMONICS = 3              # period score: sum of log power at f, 2f and 3f (harmonic product)
HIL_SCORE = "whitened"
HIL_WHITEN_HALF_WIDTH_BPM = 6.0
HIL_TRACK_WEIGHT = 0.5
HIL_PEAK_DISTANCE_FRACTION = 0.65
HIL_INTERVAL_TOLERANCE = 0.20
MIN_ACF_SCORE = 0.0 # coverage first

WAVELET_N_SCALES = 12                 # centre frequencies, log-spaced over the band (tested, not adopted)


## 2. Clock alignment method (In notebook: Part 3, section 1.3)
# Clock alignment between BCG and Polar: a start offset and a drift that grows over the night
ALIGN_SEGMENT_SECONDS = 300
ALIGN_STEP_SECONDS = 900
ALIGN_MAX_LAG_SECONDS = 240
ALIGN_DRIFT_GRID_S_PER_H = np.arange(-10.0, 60.5, 1.0)
ALIGN_MIN_PEAK_Z = 4.5
ALIGN_LOCK_TOLERANCE_S = 5.0
ALIGN_MAX_OFFSET_SECONDS = 60
ALIGN_MIN_LOCKED_STRETCHES = 5 # fix 1.8(was 3): Stricter clock, clock alignment was fragile and fitted on the test nights
ALIGN_MAX_SLOPE_UNCERTAINTY_S_PER_H = 10 # fix 1.8: 95% interval of the drift wider than this -> fallback
ALIGN_MIN_SPAN_SECONDS = 7200

# Fallback for nights that do not lock: median offset and drift of the locked tuning nights (Section 5.2)
USE_CLOCK_ADAPTATION = True            # False: no offset, no drift (the previous behaviour)
REFERENCE_OFFSET_S = float(FINAL_SETTINGS.get("reference_offset_s", 9.07))
REFERENCE_DRIFT_S_PER_H = float(FINAL_SETTINGS.get("reference_drift_s_per_h", 16.01))

## 3. Peak detection method settings (In notebook: Part 3, section 1.7)
PK_PASSBAND = (0.7, 5.0)        # Hz; chosen on the tuning subjects (grid below)
PK_MIN_DISTANCE_S = 0.7         # s; distance of the first pass (alone, it caps the HR at 86 bpm)
PK_PROMINENCE_MAD = 2.0         # prominence threshold in units of the window's median absolute deviation
PK_MIN_INTERVALS = 8            # per 30-s window, as for the Hilbert peak step
PK_DISTANCE_MODE = "adaptive"   # "adaptive": distance follows the local HR; "fixed": PK_MIN_DISTANCE_S everywhere
PK_ADAPTIVE_FRACTION = 0.7      # distance = 0.7 x the interval of the running median HR of the previous pass
PK_ADAPTIVE_PASSES = 2          # passes after the first, fixed one
PK_ADAPTIVE_HALF_WINDOWS = 10   # running median over +/- 10 windows (about 5 min)
PK_DISTANCE_LIMITS_S = (0.4, 0.9)   # s; the adaptive distance stays inside these limits

## 4. Wrong rhythm detection method (In notebook: Part 3, section 1.9)
# Wrong-rhythm check: the Hilbert baseline against peak detection
HIL_LOCK_CHECK = True
HIL_LOCK_RATIO = 1.25
HIL_LOCK_HALF_WINDOWS = 10
HIL_LOCK_MIN_PAIRS = 5                                   # empty = first night of 3 tuning subjects

## 5. Interpretation function settings (In notebook: Part 3, section 2.1)
REF_UNSTABLE_IQR_BPM = 5.0     # a window whose reference beats vary more than this (IQR) is "unstable"

# Filter bands to compare. Yao et al. (2021): the main BCG harmonics lie at 2.9-7.8 Hz; the lower
# bound can go up to 3.5 Hz (timing) / 1.5 Hz (amplitude), the upper bound down to 15 / 20 Hz.
HIL_BANDS = {"0.7-5 Hz": (0.7, 5.0), "3-10 Hz": (3.0, 10.0), "1-10 Hz": (1.0, 10.0), "2-15 Hz": (2.0, 15.0),
             "3.5-15 Hz (Yao: timing)": (3.5, 15.0), "1.5-20 Hz (Yao: amplitude)": (1.5, 20.0),
             "2.9-7.8 Hz (Yao: main harmonics)": (2.9, 7.8)}
BRU_BANDS = {"2-15 Hz": (2.0, 15.0), "1-10 Hz": (1.0, 10.0), "0.7-5 Hz": (0.7, 5.0), "3-10 Hz": (3.0, 10.0),
             "3.5-15 Hz (Yao: timing)": (3.5, 15.0), "1.5-20 Hz (Yao: amplitude)": (1.5, 20.0),
             "2.9-7.8 Hz (Yao: main harmonics)": (2.9, 7.8)}

## 6. Brüser method settings (In notebook: Part 3, section 3.1)
BRU_COMBINED_BANDS = ((0.7, 5.0), (1.0, 10.0))
BRU_FRONTEND = FINAL_SETTINGS.get("bru_frontend", "butter")
BRU_FS = 70.0
BRU_STEP_SECONDS = 0.5
BRU_LOCAL_TOLERANCE = 0.15
MIN_BRU_CONSISTENCY = 0.0
BRU_ESTIMATORS = ("ACF", "MAP")
BRU_TRACK_WEIGHT = 2.0

### Respiratory rate estimation methods
RESP_BAND = (0.08, 0.7)
RESP_LIMITS_RPM = (6, 30)
RPM_GRID = np.arange(RESP_LIMITS_RPM[0], RESP_LIMITS_RPM[1] + 0.01, 0.1)
RESP_FS = 10.0 # breathing is slow: 10 Hz is plenty
RESP_WINDOW_SECONDS = 60
RESP_STEP_SECONDS = 15
RESP_TRACK_SCALE_RPM = 1.0
RESP_SHS_HARMONICS = 3
RESP_INTERVAL_TOLERANCE = 0.35
MIN_BREATHS = 5
MIN_RESP_ACF = 0.30 # confidence: ACF of the breathing signal at the tracked period
RESP_AGREEMENT_TOLERANCE = 0.10 # breath-peak rate and tracked rate within 10%
RESP_MAX_ARTEFACT_FRACTION = 0.30
REF_BELT_FLAT_SD = 1e-3

# Belt clock (In notebook: Part 4, section 1)
RESP_CLOCK_STRETCH_S = 600          # 10-min stretches: about 150 breaths, enough for one clear correlation peak
RESP_CLOCK_STEP_S = 900             # one stretch every 15 min
RESP_CLOCK_SEARCH_S = 240           # lags searched: ±4 min (measured lags reach ±90 s plus drift)
RESP_CLOCK_MIN_Z = 4                # candidate stretch: its correlation peak stands out (robust z)
RESP_CLOCK_MAX_OFFSET_S = 240       # candidates must lie inside the search range
RESP_CLOCK_TOLERANCE_S = 40         # locked = candidate within 40 s of the night's drift line (else a chance peak)
RESP_CLOCK_MIN_STRETCHES = 3        # a night needs >= 3 locked stretches ...
RESP_CLOCK_MIN_SPAN_S = 7200        # ... spread over >= 2 h to fit a drift
RESP_CLOCK_FALLBACK = (float(FINAL_SETTINGS.get("resp_clock_offset_s", 14.21)),
                       float(FINAL_SETTINGS.get("resp_clock_drift_s_per_h", 14.52)) / 3600)


### Subjects: the v51 splits
# Fix 1.6: ONE split over every subject with HR or belt data (sorted; [0::2] tuning, [1::2] test)
TUNE_SUBJECTS = ['01', '03', '05', '07', '09', '11', '13', '15', '17', '19', '21', '24', '26', '28', '30', '32']
TEST_SUBJECTS = ['02', '04', '06', '08', '10', '12', '14', '16', '18', '20', '22', '25', '27', '29', '31']
RESP_TUNE_SUBJECTS = TUNE_SUBJECTS        # the same subjects for HR and RR
RESP_TEST_SUBJECTS = TEST_SUBJECTS
EXCLUDED_NIGHTS = {}

### Runs 
CORRECT_BCG_RATE = True # fix 1.7: BCG rates x (1 + clock drift); False = as recorded (140 Hz)
RUN_NO_QC_COMPARISON = True # False once the QC decision is written up
QUICK_NIGHTS = []     