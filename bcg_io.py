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

"""Helper loading functions: 
Defines how a subject ID and date become a folder and file name, and the loaders. 
`load_sleep_bcg` reads the BCG format of Li et al. (2024). 

Expected outcome: The sampling frequency is read from the file (140 Hz in this dataset). 
A `ValueError` means a file with an unexpected second row."""

def subject_id_to_folder(subject_id):
    value = str(subject_id).strip()
    if value.lower().startswith("s"):
        value = value[1:]
    return value.zfill(2)

def date_to_filename_date(date):
    return pd.Timestamp(date).strftime("%Y%m%d")

def find_subject_date_files(files, subject_folder, date_string, signal_label):
    matches = [
        p for p in files
        if subject_folder in p.parts
        and date_string in p.name
        and signal_label.lower() in p.stem.lower()
    ]
    return matches

def load_sleep_bcg(file_path):
    """
    Format-specific loader:
    line 1 = header;
    line 2 = first sample, timestamp and sampling frequency;
    remaining lines = subsequent BCG samples.
    """
    with open(file_path, "r", encoding="utf-8-sig") as f:
        header_line = f.readline().strip()
        metadata_line = f.readline().strip()
        header = next(csv.reader([header_line]))
        metadata_values = next(csv.reader([metadata_line]))
        if len(metadata_values) < 3:
            raise ValueError(
                f"Unexpected metadata row: {metadata_line}"
            )
        first_sample = float(metadata_values[0])
        timestamp = float(metadata_values[1])
        fs = float(metadata_values[2])
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"Invalid sampling frequency: {fs}")
        remaining = pd.read_csv(
            f, header=None, usecols=[0]
        ).iloc[:, 0]

    remaining = pd.to_numeric(
        remaining, errors="coerce"
    ).to_numpy(dtype=float)

    signal = np.concatenate(([first_sample], remaining))
    metadata = {
        "header": header,
        "timestamp": timestamp,
        "fs": fs,
        "n_samples": len(signal),
        "duration_seconds": len(signal) / fs
    }
    return signal, metadata

# New fucnctions to load BCG and reference signals, and to load the subject-night table from data_info.xlsx (different from Google Colab Notebook)
def load_bcg(s, d, kind="BCG"):
    """Signal + metadata: the converted .npy in Cache/data_npy, else the CSV."""
    name = f"{s}_{d}_{kind}"
    for folder in (LOCAL_NPY_DIR, NPY_DIR):
        if (folder / f"{name}.npy").exists():
            return np.load(folder / f"{name}.npy").astype(float), json.loads((folder / f"{name}.json").read_text())
    sub = "BCG" if kind == "BCG" else "Reference/resp"
    x, meta = load_sleep_bcg(SLEEP_DATA_DIR / s / sub / f"{name}.csv")
    return np.asarray(x, dtype=float), meta


def load_bcg_meta(s, d, kind="BCG"):
    """Metadata only (start time, fs): reads the small .json, not the signal."""
    for folder in (LOCAL_NPY_DIR, NPY_DIR):
        p = folder / f"{s}_{d}_{kind}.json"
        if p.exists():
            return json.loads(p.read_text())
    return load_bcg(s, d, kind)[1]


def load_rr_table(s, d):
    return pd.read_csv(SLEEP_DATA_DIR / s / "Reference" / "RR" / f"{s}_{d}_RR.csv")


def load_data_info():
    """Clean subject-night table from data_info.xlsx (same steps as the v51 Part 1 cleaning cell)."""
    info = pd.read_excel(SLEEP_INFO_DIR / "data_info.xlsx")
    info.columns = [str(c).strip() for c in info.columns]
    info = info.rename(columns={"Subject": "subject", "Date": "date", "bcg": "BCG", "rr": "RR", "Resp": "resp", "RESP": "resp"})
    info["subject"] = info["subject"].ffill()
    info["date"] = pd.to_datetime(info["date"], errors="coerce")
    info = info.dropna(subset=["date"]).copy()                 # removes the Excel summary rows
    for col in ("BCG", "RR", "resp"):
        info[col] = pd.to_numeric(info[col], errors="coerce")
    info["subject_key"] = info["subject"].astype(str).str.extract(r"(\d+)", expand=False).str.zfill(2)
    info["date_key"] = info["date"].dt.strftime("%Y%m%d")
    info = info.dropna(subset=["subject_key", "date_key"])
    assert not info.duplicated(["subject_key", "date_key"]).any(), "duplicate subject/date rows in data_info.xlsx"
    return info


def _night_pool(info, ref_flag, ref_folder, ref_suffix):
    """Nights with BCG and this reference, whose files really exist."""
    rows = info[(info.BCG == 1) & (info[ref_flag] == 1)]
    exists = np.array([(SLEEP_DATA_DIR / s / "BCG" / f"{s}_{d}_BCG.csv").exists()
                       and (SLEEP_DATA_DIR / s / "Reference" / ref_folder / f"{s}_{d}_{ref_suffix}.csv").exists()
                       for s, d in zip(rows.subject_key, rows.date_key)], dtype=bool)
    return rows[exists].drop_duplicates(["subject_key", "date_key"]).reset_index(drop=True)


def night_pools():
    """(HR nights, belt nights), without the nights in EXCLUDED_NIGHTS."""
    info = load_data_info()
    keep = lambda t: t[[(s, d) not in EXCLUDED_NIGHTS for s, d in zip(t.subject_key, t.date_key)]].reset_index(drop=True)
    return keep(_night_pool(info, "RR", "RR", "RR")), keep(_night_pool(info, "resp", "resp", "resp"))


def quick_nights(pool, subjects, n=3):
    """QUICK_NIGHTS from config.py, or else the first night of the first n tuning subjects."""
    if QUICK_NIGHTS:
        return list(QUICK_NIGHTS)
    first = pool[pool.subject_key.isin(subjects)].groupby("subject_key").date_key.first()
    return [(s, d) for s, d in first.items()][:n]