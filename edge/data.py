"""Download and load SKAB -- the Skoltech Anomaly Benchmark.

SKAB (https://github.com/waico/SKAB) is a testbed of a water-circulation rig
(pump, valves, tank) instrumented with industrial sensors and logged at 1 Hz:

    Accelerometer1RMS, Accelerometer2RMS  vibration RMS on the pump [g]
    Current        motor current [A]
    Pressure       loop pressure [bar]
    Temperature    motor temperature [C]
    Thermocouple   fluid temperature [C]
    Voltage        motor voltage [V]
    Volume Flow RateRMS  flow [l/min]
    anomaly        1 during an induced fault (valve closures, cavitation, rotor imbalance ...)

Files are small CSVs (~4 MB in total) pulled from the GitHub repo on first run.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

RAW = "https://raw.githubusercontent.com/waico/SKAB/master/data/"
FILES = (["anomaly-free/anomaly-free.csv"]
         + [f"valve1/{i}.csv" for i in range(16)]
         + [f"valve2/{i}.csv" for i in range(4)]
         + [f"other/{i}.csv" for i in range(1, 15)])
SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
           "Thermocouple", "Voltage", "Volume Flow RateRMS"]
DATA = Path(__file__).resolve().parent.parent / "data" / "skab"


def download(verbose: bool = True) -> Path:
    for f in FILES:
        dst = DATA / f
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(f"downloading SKAB {f}")
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(RAW + f, tmp)
        tmp.rename(dst)
    return DATA


def load_experiments() -> dict[str, pd.DataFrame]:
    """Return {name: dataframe} for every labelled experiment (not the anomaly-free run)."""
    download()
    out = {}
    for f in FILES[1:]:
        df = pd.read_csv(DATA / f, sep=";", index_col="datetime", parse_dates=True)
        out[f.removesuffix(".csv")] = df
    return out


def load_anomaly_free() -> pd.DataFrame:
    download()
    return pd.read_csv(DATA / FILES[0], sep=";", index_col="datetime", parse_dates=True)


if __name__ == "__main__":
    download()
