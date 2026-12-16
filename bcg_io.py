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
