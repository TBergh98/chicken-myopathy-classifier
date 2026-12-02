"""Call-level acoustic features aggregated per bird. Feature choice: docs/literature_review.md §2.3."""
from __future__ import annotations

import librosa
import numpy as np
import pandas as pd
import pywt
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import butter, sosfiltfilt

SR = 16_000            # native rate of every file; no resampling
N_FFT, HOP = 1024, 256  # 64 ms window, 16 ms hop
BAND = (500, 6000)     # broiler calls sit around 1-4 kHz; cuts fan/handling rumble
TOP_DB = 30            # call = frames within 30 dB of the recording's loudest frame
CALL_S = (0.05, 1.5)   # keep segments of plausible call length
F0_RANGE = (500, 5000)
N_MFCC = 13

CORE = ["duration_s", "f0_median_hz", "f0_trend_hz_per_10ms", "peak_freq_hz", "spectral_entropy",
        "wavelet_entropy", "flatness", "centroid_hz", "bandwidth_hz", "max_level_db"]
MFCC = [f"mfcc{i}" for i in range(1, N_MFCC + 1)]


def load(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr}")
    sos = butter(4, BAND, btype="band", fs=SR, output="sos")
    return sosfiltfilt(sos, y.mean(axis=1)).astype(np.float32)


def wavelet_entropy(x: np.ndarray, wavelet: str = "db4") -> float:
    """Normalised Shannon entropy of the relative energy per DWT level (cf. Mahdavian et al. 2021)."""
    level = min(5, pywt.dwt_max_level(len(x), wavelet))
    if level < 1:
        return np.nan
    energy = np.array([np.sum(c ** 2) for c in pywt.wavedec(x, wavelet, level=level)])
    p = energy / (energy.sum() + 1e-12)
    return float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))


def call_table(y: np.ndarray) -> pd.DataFrame:
    """One row per detected call."""
    mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    power = mag ** 2
    p = power / (power.sum(axis=0, keepdims=True) + 1e-12)
    entropy = -(p * np.log(p + 1e-12)).sum(axis=0) / np.log(p.shape[0])
    centroid = librosa.feature.spectral_centroid(S=mag, sr=SR)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=mag, sr=SR)[0]
    flatness = librosa.feature.spectral_flatness(S=mag)[0]
    level_db = 20 * np.log10(librosa.feature.rms(S=mag, frame_length=N_FFT)[0] + 1e-10)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=power, sr=SR)),
                                n_mfcc=N_MFCC + 1)[1:]
    freqs = librosa.fft_frequencies(sr=SR, n_fft=N_FFT)

    # ponytail: energy-threshold segmentation; swap for a trained call detector (Soster et al. 2025) if noise dominates
    rows = []
    for start, end in librosa.effects.split(y, top_db=TOP_DB, frame_length=N_FFT, hop_length=HOP):
        dur = (end - start) / SR
        if not CALL_S[0] <= dur <= CALL_S[1]:
            continue
        a, b = start // HOP, max(end // HOP, start // HOP + 1)
        # pYIN only on the call (~5x faster than on the whole recording)
        f0, voiced, _ = librosa.pyin(y[start:end], fmin=F0_RANGE[0], fmax=F0_RANGE[1], sr=SR,
                                     frame_length=N_FFT, hop_length=HOP)
        idx = np.flatnonzero(voiced)
        f = f0[idx]
        rows.append({
            "duration_s": dur,
            "f0_median_hz": np.median(f) if len(f) >= 3 else np.nan,
            # slope over time in 10 ms units -> Hz per 10 ms, as in Soster et al. 2025
            "f0_trend_hz_per_10ms": np.polyfit(idx * HOP / SR * 100, f, 1)[0] if len(f) >= 3 else np.nan,
            "peak_freq_hz": freqs[power[:, a:b].mean(axis=1).argmax()],
            "spectral_entropy": entropy[a:b].mean(),
            "wavelet_entropy": wavelet_entropy(y[start:end]),
            "flatness": flatness[a:b].mean(),
            "centroid_hz": centroid[a:b].mean(),
            "bandwidth_hz": bandwidth[a:b].mean(),
            "max_level_db": level_db[a:b].max(),
            **dict(zip(MFCC, mfcc[:, a:b].mean(axis=1))),
        })
    return pd.DataFrame(rows, columns=CORE + MFCC)


def bird_features(path: str, duration_s: float) -> dict:
    calls = call_table(load(path))
    out = {"n_calls": len(calls), "call_rate_per_min": len(calls) / duration_s * 60,
           "voiced_call_ratio": calls["f0_median_hz"].notna().mean() if len(calls) else np.nan}
    for c in CORE:
        out[f"{c}_median"] = calls[c].median()
        out[f"{c}_iqr"] = calls[c].quantile(0.75) - calls[c].quantile(0.25)
    out.update({f"{c}_median": calls[c].median() for c in MFCC})
    return out


def extract_all(df: pd.DataFrame, n_jobs: int = -1) -> pd.DataFrame:
    rows = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(bird_features)(p, d) for p, d in zip(df["path"], df["duration_s"]))
    return pd.DataFrame(rows).assign(bird_uid=df["bird_uid"].values).set_index("bird_uid").reset_index()

AUDIO_COLUMNS = (["call_rate_per_min", "voiced_call_ratio"]
                 + [f"{c}_{s}" for c in CORE for s in ("median", "iqr")]
                 + [f"{c}_median" for c in MFCC])  # n_calls excluded: it scales with recording length
