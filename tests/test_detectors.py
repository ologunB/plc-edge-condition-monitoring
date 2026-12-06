"""Checks on synthetic data (run: python -m pytest -q)."""
import numpy as np
import pandas as pd

from edge.data import SENSORS
from edge.detectors import make_all
from edge.features import window_features
from edge.modbus_demo import StreamingEWMA


def test_every_detector_scores_a_shift_higher():
    rng = np.random.default_rng(0)
    normal = rng.standard_normal((500, 32))
    shifted = normal[:50] + 4.0
    for det in make_all():
        det.fit(normal)
        assert np.median(det.score(shifted)) > np.median(det.score(normal[:50])), det.name


def test_streaming_ewma_matches_batch():
    from edge.detectors import EWMA
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 8))
    batch = EWMA().fit(X).score(X)
    st = StreamingEWMA(X.mean(0), X.std(0) + 1e-9)
    assert np.allclose([st.step(r) for r in X], batch)


def test_window_features_are_causal():
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.standard_normal((100, len(SENSORS))), columns=SENSORS)
    f1 = window_features(df)
    df2 = df.copy(); df2.iloc[80:] += 100.0          # change the future only
    f2 = window_features(df2)
    pd.testing.assert_frame_equal(f1.iloc[:80], f2.iloc[:80])
