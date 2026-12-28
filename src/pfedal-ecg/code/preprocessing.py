"""Turn long ECG recordings into single heartbeats with a label."""
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample

from config import CLASSES, DATABASES, PACED_RECORDS, find_input

FS = 360                    # all recordings are converted to 360 samples per second
BEAT_LENGTH = 128           # every heartbeat is stretched or squeezed to 128 values
START_AFTER_PREV_R = 0.14   # a segment starts 0.14 s after the previous R-peak ...
END_AFTER_R = 0.28          # ... and ends 0.28 s after the current R-peak
RR_HISTORY = 10             # number of previous RR intervals for the "near" ratio

# symbols written by the cardiologists -> class (AAMI standard)
SYMBOL_TO_CLASS = {**dict.fromkeys("NLRej", "N"), **dict.fromkeys("AaJS", "S"), **dict.fromkeys("VE", "V"), "F": "F"}
OTHER_BEATS = set("/fQ?Brn")  # real beats without one of the 4 classes: only needed to measure the RR intervals


def read_record(folder, name, lead):
    """Read one lead, the R-peak positions and the beat symbols of a recording, all at 360 Hz."""
    path = str(folder / name)
    header = wfdb.rdheader(path)

    signal = wfdb.rdrecord(path, channels=[header.sig_name.index(lead)]).p_signal[:, 0]
    annotation = wfdb.rdann(path, "atr")
    
    is_beat = np.array([s in SYMBOL_TO_CLASS or s in OTHER_BEATS for s in annotation.symbol])
    r_peaks, symbols = annotation.sample[is_beat], np.array(annotation.symbol)[is_beat]
    
    if header.fs != FS:
        signal = resample(signal, round(len(signal) * FS / header.fs))
        r_peaks = np.round(r_peaks * FS / header.fs).astype(int)
    
    return signal, r_peaks, symbols


def cut_beats(signal, r_peaks, symbols):
    """Cut a recording into heartbeats. Every value only uses the current and earlier beats, never later ones."""
    rr = np.diff(r_peaks)                                        # rr[i - 1] = time between beat i - 1 and beat i
    segments, rows = [], []
    
    for i in range(RR_HISTORY + 1, len(r_peaks)):                # the first beats have no complete RR history
        start = r_peaks[i - 1] + int(START_AFTER_PREV_R * FS)
        end = r_peaks[i] + int(END_AFTER_R * FS)
        
        if symbols[i] not in SYMBOL_TO_CLASS or end > len(signal) or r_peaks[i] <= r_peaks[i - 1]:
            continue
        
        segment = signal[start:end]
        segment = np.interp(np.linspace(0, len(segment) - 1, BEAT_LENGTH), np.arange(len(segment)), segment)
        segments.append((segment - segment.mean()) / (segment.std() + 1e-8))     # z-score of this beat only
        current, previous = rr[i - 1], rr[: i - 1]
        
        rows.append({"start": start,
                     "end": end,
                     "r_peak": r_peaks[i],
                     "label": SYMBOL_TO_CLASS[symbols[i]],
                     "pre_rr_ratio": current / previous.mean(),
                     "near_pre_rr_ratio": current / previous[-RR_HISTORY:].mean()})
    
    return np.array(segments, dtype=np.float32), pd.DataFrame(rows)


def preprocess_database(db):
    """All heartbeats of a database: segments (beats, 128) and a table with one row per beat."""
    folder = find_input(f"{DATABASES[db]['first_record']}.hea").parent
    names = [n for n in (folder / "RECORDS").read_text().split() if not (db == "mitdb" and n in PACED_RECORDS)]
    segments, tables = [], []
    
    for name in names:
        seg, table = cut_beats(*read_record(folder, name, DATABASES[db]["lead"]))
        segments.append(seg)
        tables.append(table.assign(record=name))
    
    table = pd.concat(tables, ignore_index=True)
    table["y"] = table["label"].map(CLASSES.index)
    
    return np.concatenate(segments), table
