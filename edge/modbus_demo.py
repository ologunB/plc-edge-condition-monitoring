"""Edge loop over Modbus TCP -- how a detector sits next to a PLC.

    python -m edge.modbus_demo            (needs: pip install pymodbus==3.16.3)

What runs (all on localhost, no hardware):

  "PLC"  : a pymodbus TCP server holds the register map, and a "PLC" client writes
           the next SKAB sample into holding registers 0..7 each scan as scaled
           INT16 (value * 100), like a PLC exposing analog inputs. Coil 0 is the
           "condition alarm" the PLC reads back.
  "edge" : a Modbus client (the edge box / IPC). Every scan it reads the 8
           registers, unscales them, updates an EWMA detector one sample at a
           time, and writes the alarm back to coil 0 so the PLC can act on it
           (HMI lamp, interlock, maintenance ticket...).

Real plants increasingly use OPC UA instead of Modbus for this (typed, browsable
tags, security). The structure is the same -- swap the client for asyncua.
"""
from __future__ import annotations

import asyncio
import time

import numpy as np

from .data import SENSORS, load_experiments

SCALE = 100.0
PORT = 5020
N_SAMPLES = 600       # run through 10 minutes of plant data (as fast as possible)
CALIB = 400           # first 400 samples = commissioning window (healthy)


class StreamingEWMA:
    """One-sample-at-a-time EWMA detector: exactly what you would port to a PLC function block."""

    def __init__(self, mu, sd, lam=0.1, threshold=None):
        self.mu, self.sd, self.lam = mu, sd, lam
        self.acc = np.zeros_like(mu)
        self.k = 1 / np.sqrt(lam / (2 - lam))
        self.threshold = threshold

    def step(self, x):
        self.acc = self.lam * (x - self.mu) / self.sd + (1 - self.lam) * self.acc
        return float(np.max(np.abs(self.acc)) * self.k)


async def main(file="valve1/1"):
    from pymodbus.client import AsyncModbusTcpClient
    from pymodbus.datastore import ModbusDeviceContext, ModbusSequentialDataBlock, ModbusServerContext
    from pymodbus.server import ModbusTcpServer

    df = load_experiments()[file]
    X = df[SENSORS].to_numpy()[:N_SAMPLES]
    y = df["anomaly"].to_numpy()[:N_SAMPLES]

    # ---------------- "PLC" side
    # pymodbus data blocks start at address 1 (Modbus "register 1" = protocol offset 0)
    device = ModbusDeviceContext(hr=ModbusSequentialDataBlock(1, [0] * 16),
                                 co=ModbusSequentialDataBlock(1, [0] * 8))
    ctx = ModbusServerContext(devices=device, single=True)
    server = ModbusTcpServer(ctx, address=("127.0.0.1", PORT))
    server_task = asyncio.create_task(server.serve_forever())
    await asyncio.sleep(0.3)

    plc = AsyncModbusTcpClient("127.0.0.1", port=PORT)
    await plc.connect()

    async def plc_write_inputs(row):
        regs = [int(np.clip(round(v * SCALE), -32768, 32767)) & 0xFFFF for v in row]
        await plc.write_registers(0, regs)    # function code 16 = write multiple holding registers

    # ---------------- "edge" side
    client = AsyncModbusTcpClient("127.0.0.1", port=PORT)
    await client.connect()
    calib = X[:CALIB]
    det = StreamingEWMA(calib.mean(0), calib.std(0) + 1e-9)
    calib_scores = [det.step(r) for r in calib]
    det.threshold = float(np.quantile(calib_scores, 0.995))

    alarms, lat, plc_seen = [], [], 0
    for t in range(N_SAMPLES):
        await plc_write_inputs(X[t])
        t0 = time.perf_counter()
        rr = await client.read_holding_registers(0, count=len(SENSORS))
        raw = np.array(rr.registers, dtype=np.uint16).astype(np.int16) / SCALE
        alarm = det.step(raw) > det.threshold if t >= CALIB else False
        await client.write_coil(0, bool(alarm))
        lat.append((time.perf_counter() - t0) * 1e3)
        alarms.append(alarm)
        plc_seen += int((await plc.read_coils(0, count=1)).bits[0])   # PLC reads the alarm back

    client.close()
    plc.close()
    await server.shutdown()
    server_task.cancel()

    alarms = np.array(alarms)
    test = slice(CALIB, N_SAMPLES)
    tp = int((alarms[test] & (y[test] == 1)).sum()); fp = int((alarms[test] & (y[test] == 0)).sum())
    print(f"Modbus edge loop on SKAB {file}: {N_SAMPLES} scans, threshold {det.threshold:.2f}")
    print(f"  read+detect+write round trip: median {np.median(lat):.2f} ms, p99 {np.percentile(lat, 99):.2f} ms")
    print(f"  alarms in test window: {int(alarms[test].sum())} (true positives {tp}, false positives {fp}; "
          f"anomalous samples {int(y[test].sum())}); PLC saw the alarm coil set in {plc_seen} scans")
    return {"median_ms": float(np.median(lat)), "p99_ms": float(np.percentile(lat, 99)), "tp": tp, "fp": fp,
            "anomalous": int(y[test].sum()), "alarms": int(alarms[test].sum())}


if __name__ == "__main__":
    asyncio.run(main())
