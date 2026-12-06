"""Condition monitoring at the edge on SKAB -- run everything and save results/.

    python run.py

For every SKAB experiment (34 runs of a pump/valve rig, 1 Hz):
  * the first 400 samples are the "commissioning" window (healthy, used for fitting
    and for setting the alarm threshold) -- the SKAB benchmark convention;
  * the rest is monitored online and compared with the fault labels.
Then each detector is timed as if it ran on an edge device: single-sample latency,
model size and peak memory.
"""
from __future__ import annotations

import asyncio
import logging
import pickle
import time
import tracemalloc
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from edge.data import SENSORS, load_experiments
from edge.detectors import make_all
from edge.features import WINDOW, window_features

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
CALIB = 400
QUANTILE = 0.99   # alarm threshold = 99th percentile of healthy calibration scores
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
RAW_INPUT = {"z-score (raw sensors)", "EWMA chart (raw sensors)"}


def detect_all(exps):
    """Return per-detector arrays of (labels, alarms, scores, file) on the monitored part."""
    names = [d.name for d in make_all()]
    res = {n: {"y": [], "alarm": [], "file": []} for n in names}
    example = {}
    for fname, df in exps.items():
        X_raw = df[SENSORS].to_numpy()
        F = window_features(df).to_numpy()
        y = df["anomaly"].to_numpy().astype(int)
        for det in make_all():
            if det.name in RAW_INPUT:
                det.fit(X_raw[:CALIB]); s = det.score(X_raw)
                s_cal = s[:CALIB]
            else:
                det.fit(F[WINDOW - 1:CALIB]); s = np.full(len(df), np.nan)
                s[WINDOW - 1:] = det.score(F[WINDOW - 1:])
                s_cal = s[WINDOW - 1:CALIB]
            thr = np.quantile(s_cal, QUANTILE)
            alarm = s > thr
            res[det.name]["y"].append(y[CALIB:]); res[det.name]["alarm"].append(alarm[CALIB:])
            res[det.name]["file"] += [fname] * (len(df) - CALIB)
            if fname == "valve1/3":
                example[det.name] = (s, thr)
    for n in res:
        res[n]["y"] = np.concatenate(res[n]["y"]); res[n]["alarm"] = np.concatenate(res[n]["alarm"])
    return res, example


def scores_table(res):
    rows = []
    for n, r in res.items():
        y, a = r["y"] == 1, r["alarm"]
        tp, fp, fn, tn = (a & y).sum(), (a & ~y).sum(), (~a & y).sum(), (~a & ~y).sum()
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        rows.append({"detector": n, "F1": 2 * prec * rec / max(prec + rec, 1e-9), "precision": prec, "recall": rec,
                     "FAR %": 100 * fp / max(fp + tn, 1), "MAR %": 100 * fn / max(fn + tp, 1),
                     "median delay [s]": detection_delay(r)})
    return pd.DataFrame(rows)


def detection_delay(r):
    """Median seconds from the start of each labelled fault to the first alarm inside it."""
    y, a, f = r["y"], r["alarm"], np.array(r["file"])
    delays = []
    prev, new_file = np.r_[0, y[:-1]], np.r_[True, f[1:] != f[:-1]]
    starts = np.nonzero((y == 1) & ((prev == 0) | new_file))[0]
    for s in starts:
        e = s
        while e < len(y) and y[e] == 1 and f[e] == f[s]:
            e += 1
        hit = np.nonzero(a[s:e])[0]
        if hit.size:
            delays.append(hit[0])
    return float(np.median(delays)) if delays else float("nan")


def edge_benchmark(exps):
    """Latency / size / memory for single-sample inference, like one PLC scan."""
    df = exps["valve1/0"]
    X_raw, F = df[SENSORS].to_numpy(), window_features(df).to_numpy()
    rows = []
    for det in make_all():
        X = X_raw if det.name in RAW_INPUT else F[WINDOW - 1:]
        det.fit(X[:CALIB])
        x = X[CALIB:CALIB + 1]
        for _ in range(20):
            det.score(x)  # warm-up
        times = []
        for _ in range(500):
            t0 = time.perf_counter(); det.score(x); times.append(time.perf_counter() - t0)
        tracemalloc.start(); [det.score(x) for _ in range(50)]; _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        rows.append({"detector": det.name, "median latency [us]": 1e6 * np.median(times),
                     "p99 latency [us]": 1e6 * np.percentile(times, 99),
                     "model size [kB]": len(pickle.dumps(det)) / 1024, "peak inference memory [kB]": peak / 1024})
    return pd.DataFrame(rows)


def plots(exps, example, table, bench):
    df = exps["valve1/3"]
    fig, axs = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    t = np.arange(len(df))
    for ax, s in zip(axs[:2], ["Accelerometer1RMS", "Pressure"]):
        ax.plot(t, df[s], lw=0.8); ax.set_ylabel(s, fontsize=8)
    for ax, n in zip(axs[2:], ["EWMA chart (raw sensors)", "MLP autoencoder (features)"]):
        s, thr = example[n]
        ax.plot(t, s, lw=0.8, color="tab:purple"); ax.axhline(thr, color="r", ls="--", lw=0.8)
        ax.set_ylabel(n.split(" (")[0] + "\nscore", fontsize=8); ax.set_yscale("log")
    for ax in axs:
        ax.fill_between(t, 0, 1, where=df["anomaly"].to_numpy() == 1, transform=ax.get_xaxis_transform(),
                        color="orange", alpha=0.25, lw=0)
        ax.axvline(CALIB, color="k", ls=":", lw=0.8)
    axs[0].set_title("SKAB valve1/3: shaded = labelled fault, dotted = end of commissioning window")
    axs[-1].set_xlabel("time [s]")
    fig.tight_layout(); fig.savefig(OUT / "01_example_timeline.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(table))
    for i, (col, c) in enumerate([("F1", "tab:green"), ("precision", "tab:blue"), ("recall", "tab:orange")]):
        axs[0].bar(x + (i - 1) * 0.27, table[col], 0.27, label=col, color=c)
    axs[0].set_xticks(x, [n.replace(" (", "\n(") for n in table.detector], fontsize=7)
    axs[0].set(ylim=(0, 1), title="Detection quality on all 34 SKAB runs"); axs[0].legend(fontsize=8)
    m = table.merge(bench, on="detector")
    axs[1].scatter(m["median latency [us]"], m["F1"], s=40 + m["model size [kB]"])
    for _, r in m.iterrows():
        axs[1].annotate(r.detector.split(" (")[0], (r["median latency [us]"], r["F1"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    axs[1].set(xscale="log", xlabel="single-sample inference latency [us] (Python, laptop CPU)", ylabel="F1",
               title="Edge trade-off (marker size ~ model size)")
    fig.tight_layout(); fig.savefig(OUT / "02_detector_comparison.png"); plt.close(fig)


def md_table(df, fmt="{:.3g}"):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |"
            for r in df.itertuples(index=False)]
    return head + "\n" + "\n".join(body)


def main():
    t0 = time.time()
    exps = load_experiments()
    res, example = detect_all(exps)
    table = scores_table(res)
    bench = edge_benchmark(exps)
    plots(exps, example, table, bench)
    table.round(4).to_csv(OUT / "detection_metrics.csv", index=False)
    bench.round(2).to_csv(OUT / "edge_benchmark.csv", index=False)
    lines = ["# Results (generated by run.py)\n",
             f"SKAB: {len(exps)} runs, {sum(len(d) for d in exps.values())} samples; first {CALIB} samples of each run "
             f"used for fitting, alarm threshold = {int(QUANTILE*100)}th percentile of healthy scores.\n",
             "## Detection (all monitored samples pooled)\n", md_table(table),
             "\n## Edge cost of one inference (one PLC scan)\n", md_table(bench)]
    try:
        logging.getLogger("pymodbus").setLevel(logging.ERROR)
        from edge.modbus_demo import main as modbus_main
        mb = asyncio.run(modbus_main())
        lines += ["\n## Modbus TCP edge loop (edge/modbus_demo.py, SKAB valve1/1, EWMA)\n",
                  f"Read 8 registers + detect + write alarm coil: median {mb['median_ms']:.2f} ms, "
                  f"p99 {mb['p99_ms']:.2f} ms per scan (localhost). Alarms {mb['alarms']}, true positives {mb['tp']}, "
                  f"false positives {mb['fp']}, labelled anomalous samples {mb['anomalous']}."]
    except ImportError:
        lines.append("\n(Modbus demo skipped: pip install pymodbus==3.16.3)")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nDone in {time.time()-t0:.1f} s. Figures in {OUT}/")


if __name__ == "__main__":
    main()
