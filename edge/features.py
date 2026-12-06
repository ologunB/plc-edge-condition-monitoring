"""Causal window features -- each feature at time t only uses samples up to t,
which is what an edge device or PLC can actually compute online.

Per sensor, over the last W samples:
    mean, std, rms (of the de-meaned signal = AC RMS), kurtosis (spikiness / impacts),
    hf_ratio  = share of spectral energy in the upper half of the band (FFT)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from .data import SENSORS

WINDOW = 30  # samples (= 30 s at 1 Hz)


def window_features(df: pd.DataFrame, window: int = WINDOW) -> pd.DataFrame:
    out = {}
    for s in SENSORS:
        x = df[s].astype(float)
        roll = x.rolling(window, min_periods=window)
        mean, std = roll.mean(), roll.std(ddof=0)
        out[f"{s}|mean"] = mean
        out[f"{s}|std"] = std
        out[f"{s}|kurt"] = roll.kurt().fillna(0.0)
        # spectral: energy share above half the Nyquist frequency
        v = x.to_numpy()
        hf = np.full(len(v), np.nan)
        if len(v) >= window:
            win = sliding_window_view(v, window)
            win = win - win.mean(axis=1, keepdims=True)
            p = np.abs(np.fft.rfft(win * np.hanning(window), axis=1)) ** 2
            half = p.shape[1] // 2
            hf[window - 1:] = p[:, half:].sum(1) / (p[:, 1:].sum(1) + 1e-12)
        out[f"{s}|hf_ratio"] = hf
    feats = pd.DataFrame(out, index=df.index)
    return feats
