"""L1, low-frequency scan (renata_review plan of attack, 5 Dec 2026): flow and volume per cycle at 1, 2, 5, 10, 20 and
50 Hz, then the standard 100-1600 Hz full scan in the same run, open loop, 2.5 V by the RSD3305P.

Why: the November pumps were never scanned below 100 Hz, so their fill time constant is unknown (261030-1, 1-2 Nov:
about 29 ms). Low-frequency steps are long, because the flow sensor lags and the leading 40 % of every step is
discarded (Paper/CLAUDE.md section 8); 1 s sweeps are unusable.

Per low frequency: f for dur_s (1 Hz 60 s, 2 Hz 40 s, 5 Hz 30 s, 10-50 Hz 20 s), then 10 s at 0 Hz. Then the
full scan block-for-block as make_config_prime_scan.py --scan-only (12 frequencies x 10 s, 5 s at 0 Hz between).
Analysis: volume per cycle = mean flow over the last 60 % / (60 f).

usage: python make_config_lowf_scan.py --pump <id> [--v 2500] [--supply rsd3305p|manual] [--address COM7] [--out <file>]
"""
import argparse
import json

ap = argparse.ArgumentParser(description="L1 low-frequency scan + full scan")
ap.add_argument("--pump", required=True)
ap.add_argument("--v", type=int, default=2500)
ap.add_argument("--supply", choices=("rsd3305p", "manual"), default="rsd3305p")
ap.add_argument("--address", default="COM7")
ap.add_argument("--out", default="config_lowf_scan.json")
a = ap.parse_args()
if not 0 < a.v <= 2500:
    raise SystemExit("--v must be 1..2500 mV")

LOW = [(1, 60.0), (2, 40.0), (5, 30.0), (10, 20.0), (20, 20.0), (50, 20.0)]
SCAN = [100, 150, 200, 300, 400, 500, 600, 700, 800, 1000, 1300, 1600]


def const(f, s, **kw):
    b = {"type": "constant", "frequency_hz": int(f), "duration_s": float(s), "repeat": 1, "settle_ms": 0}
    b.update(kw)
    return b


tests = [const(0, 10.0)]
if a.supply == "rsd3305p":
    tests.append({"type": "voltage", "voltage_mv": a.v, "while_waiting": "zero", "settle_s": 5,
                  "note": f"{a.v / 1000:.2f} V by the supply"})
for f, d in LOW:
    tests += [const(f, d, level_mv=a.v, section="lowf", check_hz=f), const(0, 10.0)]
for f in SCAN:
    tests += [const(f, 10.0, level_mv=a.v, section="scan_A", rep=0, check_hz=f), const(0, 5.0)]

supply = ({"mode": "rsd3305p", "channel": 1, "current_limit_ma": 60, "max_mv": 2500, "initial_mv": a.v,
           "tolerance_mv": 50, "step_timeout_s": 10, "off_on_exit": True, "eol": "LF", "address": a.address}
          if a.supply == "rsd3305p" else
          {"mode": "manual", "current_limit_ma": 60, "max_mv": 2500, "initial_mv": a.v})
total = sum(t.get("duration_s", 0) for t in tests) + 5
cfg = {
    "port": "COM3", "baud": 115200, "read_timeout_s": 0.2, "start_time": None, "end_time": None,
    "break_seconds_between_tests": 0.0, "send_zero_on_exit": True, "require_pump_id": True,
    "meta": {"name": "L1 low-frequency scan", "pump_id": a.pump,
             "description": (f"L1 (renata_review plan of attack, 5 Dec 2026): open loop at {a.v / 1000:.2f} V, "
                             f"1/2/5/10/20/50 Hz (60/40/30/20/20/20 s, 10 s at 0 Hz between), then the 100-1600 Hz "
                             f"full scan (10 s each). Volume per cycle = flow over the last 60 % / (60 f). Outlet open "
                             f"to the reservoir (pinch retracted or syringe stopcock to waste).")},
    "serial": {"protocol": "freq_only"}, "protocol": "freq_only",
    "flow_sensor": {"backend": "fluigent", "channel": 0, "sample_rate_hz": 25.0},
    "supply": supply,
    "power": {"enabled": True, "backend": "ppk2", "port": "auto", "bin_ms": 10.0, "watch_ma": 57,
              "watch_hold_ms": 300, "raw_every_min": 10, "raw_length_s": 2.0, "post_run_tail_s": 10.0},
    "tests": tests,
}
with open(a.out, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, indent=2)
print(f"wrote {a.out}: {len(tests)} blocks, about {total / 60:.1f} min")
