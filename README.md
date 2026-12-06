# plc-edge-condition-monitoring

Anomaly detection on industrial machine sensor data, built the way it would run **at the edge, next to a PLC**. It uses causal window features (RMS/std, kurtosis, spectral energy) and five detectors, from PLC-friendly statistics to small ML models: z-score, EWMA control chart, PCA-SPE, Isolation Forest and an MLP autoencoder. Every detector is timed for single-sample latency, model size and memory. A **Modbus TCP loop** reads "PLC registers", runs the detector and writes an alarm coil back. An **IEC 61131-3 Structured Text** function block shows how the simplest detector would sit inside the PLC itself.

> Starter scaffold prepared with AI assistance; experiments, extensions and write-up by Temitope Ologunbaba (in progress, Dec 2026).

## Why this matters

Unplanned downtime of pumps, compressors and motors is expensive. Most plants already have the sensors (vibration, current, pressure, temperature) wired into PLCs, but alarms are usually fixed thresholds set at commissioning. Condition monitoring and prognostics and health management (PHM) learn what *healthy* looks like and flag deviations early (Lei et al., 2020). In practice, the hard parts are not only accuracy. They are also **false alarms** (operators stop trusting the system), **limited labels** (faults are rare), **drift**, and the **compute budget** of an edge box or PLC scan cycle. This repo makes all four visible.

## Data

The **SKAB (Skoltech Anomaly Benchmark)** is a water-circulation test rig with a pump, valves and a tank. Eight sensors are logged at 1 Hz: two vibration RMS channels, motor current, voltage, pressure, motor temperature, fluid temperature and flow. Faults such as valve closures, cavitation and rotor imbalance are labelled in 34 runs (37,401 samples). `edge/data.py` downloads the CSVs (about 4 MB) from the [SKAB GitHub repo](https://github.com/waico/SKAB) on the first run. Nothing is committed here. Citation: I. D. Katser, V. O. Kozitsin, *SKAB - Skoltech Anomaly Benchmark*, Kaggle, 2020, [doi:10.34740/KAGGLE/DSV/1693952](https://doi.org/10.34740/KAGGLE/DSV/1693952). The dataset repo is GPL-3.0.

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py                 # downloads SKAB, about 30-60 s, writes results/
python -m edge.modbus_demo    # the Modbus loop on its own
python -m pytest -q
# or: make run / make test
```

Tested with Python 3.12 on macOS (Apple silicon). `pymodbus` is only needed for the Modbus demo. `run.py` skips that step if it is missing.

## What the baseline does

1. **Commissioning window.** In each run, the first 400 samples are treated as healthy, following the SKAB convention. Every detector is fitted on them, and its alarm threshold is set to the 99th percentile of its scores on that window. No fault labels are used for training. (In one run, `other/2`, a fault starts at sample 104, so its calibration window is contaminated. This is kept to match the benchmark.)
2. **Features** (`edge/features.py`, causal, 30 s window, per sensor): mean, std (equal to AC RMS), kurtosis, and the share of spectral energy in the upper half-band.
3. **Detectors** (`edge/detectors.py`):

   | detector | input | idea |
   |---|---|---|
   | z-score | raw sensors | max of the per-channel z-scores |
   | EWMA control chart | raw sensors | smoothed z-scores (Roberts 1959; NIST handbook) |
   | PCA-SPE | features | Q statistic: residual outside the healthy principal subspace |
   | Isolation Forest | features | anomalies need fewer random splits (Liu et al., 2008) |
   | MLP autoencoder | features | reconstruction error through a 16-4-16 bottleneck |

4. **Evaluation**: F1, precision, recall, false-alarm rate (FAR), missed-alarm rate (MAR) and detection delay, pooled over all monitored samples.
5. **Edge benchmark**: single-sample `score()` latency (median and p99), pickled model size, and tracemalloc peak memory.
6. **Modbus loop** (`edge/modbus_demo.py`): a pymodbus TCP server holds the register map. A "PLC" client writes each SKAB sample into holding registers as INT16 x100. The "edge" client reads them, updates a streaming EWMA detector and writes coil 0, which the PLC reads back.
7. **PLC port** (`plc/FB_EwmaDetector.st`): the same streaming EWMA written as an IEC 61131-3 function block. It has not been compiled on a PLC yet (exercise 4).

## Results

From `python run.py` (see `results/summary.md`).

| detector | F1 | precision | recall | FAR % | MAR % |
|---|---|---|---|---|---|
| z-score (raw sensors) | 0.767 | 0.696 | 0.856 | 43.4 | 14.4 |
| EWMA chart (raw sensors) | 0.758 | 0.638 | 0.934 | 61.4 | 6.6 |
| PCA-SPE (features) | 0.701 | 0.540 | 0.998 | 98.4 | 0.2 |
| Isolation Forest (features) | 0.623 | 0.629 | 0.617 | 42.1 | 38.3 |
| MLP autoencoder (features) | 0.697 | 0.541 | 0.978 | 96.1 | 2.2 |

| detector | median latency [µs] | p99 [µs] | model size [kB] | peak memory [kB] |
|---|---|---|---|---|
| z-score | 3 | 3.5 | 0.3 | 7.5 |
| EWMA | 6.7 | 8.1 | 0.4 | 7.9 |
| PCA-SPE | 120 | 207 | 7.5 | 9.3 |
| Isolation Forest | 2,970 | 5,100 | 1,500 | 224 |
| MLP autoencoder | 101 | 190 | 64 | 8.9 |

Modbus loop (localhost): reading 8 registers, detecting and writing the alarm coil took a median of 0.43 ms (p99 1.8 ms) per scan.

**Reading the results honestly:**
- About 35 % of the SKAB samples are labelled anomalous, so F1 looks better than the detectors really are. **FAR is the number to watch.** With a 99th-percentile threshold from only 400 healthy samples, every method raises far too many false alarms. The feature-based models are the worst, because their healthy window is short and the process drifts after it. The timeline below shows this: the autoencoder clearly separates the fault, but its threshold sits too low.
- The median detection delay is 0-2 s mainly because alarms are often already on when a fault starts, which is a symptom of the high FAR.
- For context, the SKAB leaderboard reports, for example, Conv-AE F1 0.78 / FAR 13.6 %, MSET F1 0.78 / FAR 39.7 % and Isolation Forest F1 0.29 / FAR 2.6 %. Its evaluation set-up differs, so do not compare these numbers line by line.
- On cost, the two statistics are about 1000x cheaper than Isolation Forest and fit trivially in a PLC scan. That is why they are ported to Structured Text.

![timeline](results/01_example_timeline.png)
![comparison](results/02_detector_comparison.png)

## From laptop to plant: mapping to a PLC / OPC UA pipeline

```
sensors -> PLC analog inputs (4-20 mA)  --scan 10-100 ms-->  PLC tags
   |                                                            |
   |   option A: in the PLC (z-score / EWMA as FB_EwmaDetector) |-> alarm bit -> HMI / interlock
   |                                                            |
   '-> option B: edge box reads tags via Modbus TCP or OPC UA --'-> feature window -> ML model
                     (edge/modbus_demo.py)                        -> alarm tag written back
                                                                  -> history -> retrain off-line
```

- **Where each piece runs.** Cheap, explainable statistics (option A) run inside the controller. Heavier models (option B) run on an industrial PC or edge gateway that reads tags over **OPC UA** (typed, browsable, secure; the modern choice) or **Modbus TCP** (simple, everywhere).
- **Budget.** All models here need under 5 ms per sample in Python, which is well inside a 1 Hz sample period. A 10 ms motion-control loop would only allow the statistics.
- **Thresholds and commissioning.** In a real deployment, the "first 400 samples" would be a commissioning record per machine, re-baselined after maintenance.

## My extensions (TODO)

- [ ] **1. Fix the false alarms.** Hold out 4 SKAB runs as validation and tune (a) the threshold quantile and margin, and (b) a persistence filter (alarm only if k of the last n samples exceed the threshold). Report FAR and MAR on the other 30 runs. *Hint:* a 5-of-10 filter is common practice on plants. Never tune on the test runs.
- [ ] **2. Handle drift.** Make the healthy statistics adapt slowly (for example, update the mean and std only while there is no alarm). Show what happens on the long `anomaly-free.csv` run. *Hint:* compare FAR on that file before and after the change. This is the classic adaptive-SPC trade-off.
- [ ] **3. Use real vibration data.** Repeat the pipeline on the CWRU bearing data (12 kHz accelerometer). Compute RMS, kurtosis, crest factor and envelope spectrum at the bearing defect frequencies (BPFO/BPFI), following Randall & Antoni (2011). *Hint:* the defect frequency formulas need the bearing geometry, which is given on the CWRU site.
- [ ] **4. Run the Structured Text block** in OpenPLC or CODESYS (both free). Feed it a recorded SKAB file and check that its alarms match `StreamingEWMA` sample for sample. *Hint:* OpenPLC can also act as a Modbus server, so you can point `modbus_demo.py` at it.
- [ ] **5. OPC UA instead of Modbus.** Re-write the edge loop with `asyncua`: a server exposing `Pump1/Vibration`, `Pump1/Current` ... and an `Alarm` variable, and a client that subscribes to data changes instead of polling. *Hint:* follow the `opcua-asyncio` examples (`server-minimal.py`, `client-subscription.py`).
- [ ] **6. Quantise and export the autoencoder** (ONNX, int8) and re-measure latency and size. Then decide, with numbers, which model you would deploy on a gateway with 256 MB RAM.

## Learning resources (free unless stated)

- **IEC 61131-3**: PLCopen overview of the PLC programming standard, at [plcopen.org/iec-61131-3](https://plcopen.org/iec-61131-3). OpenPLC (open-source runtime and editor): [autonomylogic.com](https://autonomylogic.com/)
- **OPC UA**: online reference at [reference.opcfoundation.org](https://reference.opcfoundation.org/); Python stack [opcua-asyncio](https://github.com/FreeOpcUa/opcua-asyncio)
- **Modbus in Python**: [pymodbus docs](https://pymodbus.readthedocs.io/)
- **PHM Society** (conferences, open-access papers, data challenges): [phmsociety.org](https://phmsociety.org/)
- **Datasets**: [SKAB](https://github.com/waico/SKAB), [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter), [NASA PCoE data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
- **Statistical process control**: NIST/SEMATECH e-Handbook, [EWMA control charts](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm)
- **scikit-learn**: [novelty and outlier detection guide](https://scikit-learn.org/stable/modules/outlier_detection.html)
- Papers:
  - Y. Lei et al., "Applications of machine learning to machine fault diagnosis: A review and roadmap", *Mechanical Systems and Signal Processing*, 2020. [doi:10.1016/j.ymssp.2019.106587](https://doi.org/10.1016/j.ymssp.2019.106587)
  - R. B. Randall, J. Antoni, "Rolling element bearing diagnostics - A tutorial", *MSSP*, 2011. [doi:10.1016/j.ymssp.2010.07.017](https://doi.org/10.1016/j.ymssp.2010.07.017)
  - F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest", ICDM 2008. [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17)

## License

MIT for the code in this repo (see [LICENSE](LICENSE)). The SKAB data is downloaded from its own repository under that repository's licence.
