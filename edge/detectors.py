"""Anomaly detectors, from PLC-friendly statistics to small ML models.

All detectors share one interface:
    fit(X_normal)   learn "healthy" behaviour from a commissioning window
    score(X)        higher = more anomalous
and the alarm threshold is set the same way for every method: a high quantile of
the scores on the healthy calibration data (no fault labels are used anywhere in
training -- in a real plant you rarely have them).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class ZScore:
    """Max |z| over channels. Two numbers per channel (mean, std): fits in any PLC."""
    name = "z-score (raw sensors)"

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def score(self, X):
        return np.max(np.abs((X - self.mu) / self.sd), axis=1)


class EWMA:
    """EWMA control chart on standardised channels (Roberts 1959; Montgomery ch. 9).

    z_t = lam * x_t + (1 - lam) * z_{t-1};  score = max |z_t| / sqrt(lam / (2 - lam)).
    Smoothing trades a little delay for far fewer false alarms on noisy sensors.
    """
    name = "EWMA chart (raw sensors)"

    def __init__(self, lam: float = 0.1):
        self.lam = lam

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        return self

    def score(self, X):
        Z = (X - self.mu) / self.sd
        e = np.zeros_like(Z)
        acc = np.zeros(Z.shape[1])
        for t in range(len(Z)):
            acc = self.lam * Z[t] + (1 - self.lam) * acc
            e[t] = acc
        return np.max(np.abs(e), axis=1) / np.sqrt(self.lam / (2 - self.lam))


class PCASPE:
    """PCA squared prediction error (Q statistic) -- the classic multivariate SPC tool."""
    name = "PCA-SPE (features)"

    def __init__(self, var: float = 0.95):
        self.var = var

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        self.pca = PCA(n_components=self.var, svd_solver="full").fit(self.sc.transform(X))
        return self

    def score(self, X):
        Z = self.sc.transform(X)
        R = Z - self.pca.inverse_transform(self.pca.transform(Z))
        return (R ** 2).sum(1)


class IForest:
    """Isolation Forest (Liu, Ting & Zhou 2008): anomalies are isolated by fewer random splits."""
    name = "Isolation Forest (features)"

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        self.m = IsolationForest(n_estimators=100, random_state=0).fit(self.sc.transform(X))
        return self

    def score(self, X):
        return -self.m.score_samples(self.sc.transform(X))


class AutoEncoder:
    """Small dense autoencoder (scikit-learn MLP trained to reproduce its input).

    Bottleneck forces it to learn the healthy correlations between features; the
    reconstruction error rises when those correlations break.
    """
    name = "MLP autoencoder (features)"

    def __init__(self, hidden=(16, 4, 16)):
        self.hidden = hidden

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        Z = self.sc.transform(X)
        self.m = MLPRegressor(hidden_layer_sizes=self.hidden, activation="tanh", alpha=1e-3,
                              max_iter=2000, random_state=0).fit(Z, Z)
        return self

    def score(self, X):
        Z = self.sc.transform(X)
        return ((self.m.predict(Z) - Z) ** 2).mean(1)


def make_all():
    return [ZScore(), EWMA(), PCASPE(), IForest(), AutoEncoder()]
