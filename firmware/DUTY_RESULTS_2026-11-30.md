# Carrier-PWM duty tests on the rig: results for the capsule-driver session (30 Nov 2026)

Relay for pump/capsule-driver (session offline when sent). Firmware: firmware/pump_driver_duty_samd21 (check passed, D9 -> IN1 wire present).
Rig: pump 261102-1, RSD3305P at 2.5 V -> PPK2 (ammeter) -> driver VM, 600 Hz, carrier 50 kHz. Lab-PC run folders under pump_runs/.

## Test C, lowest working duty (20261130_012740_951173_duty_C_261102-1_r4)
30 s blocks, 30 s gaps; steady mean flow (first and last seconds of each block agree: no fade within a block).

| D | V_eff | flow (uL/min) |
|---|---|---|
| 1.0 (scan 00:54, 20261130_005417_953628_scan_D1_261102-1) | 2.50 V | 311 |
| 0.40 | 1.00 V | 105 |
| 0.36 | 0.90 V | 84 |
| 0.32 | 0.80 V | 69 |
| 0.28 | 0.70 V | 54 |
| 0.24 | 0.60 V | 41 |
| 0.20 | 0.50 V | 31 |
| 0.16 | 0.40 V | 20 |

- Lowest working D is below 0.16; test C didn't reach the limit. Flow falls smoothly with V_eff (roughly V_eff^1.8).
- Drift vs D not yet separated; test A has interleaved 2.5 V D = 1 references.

## Battery current: a PPK2 trap, and a bound
- With 50 kHz carrier PWM and only the board's 100 nF on VM, the PPK2 auto-ranges ~38 times per ms.
- Its bin means read ~130 mA, with spikes to 940 mA. 98-99.7 % of the high samples come within 4 samples of a range switch (artifacts).
- This tripped test C three times at the 57 mA watch (r1-r3: 129, 125, 138 mA). The watch is now 250 mA; the supply's 60 mA limit is the protection.
- Range-3 samples read 8.6-8.8 mA, the coil current during the drive phase.
- The RSD3305P readback reads ~6 mA low (23-26 mA vs the PPK2's 29-31 at D = 1). It shows 0.0 mA in every duty block, so the true battery current at D <= 0.4 is below ~6 mA.
- Expected: D^2 x I(D = 1) = 0.16 x 29 = 4.6 mA at D = 0.4, i.e. ~7 mJ/uL vs ~14 mJ/uL at plain 2.5 V. This is a bound plus a model, not a measurement.
- A real number needs 22-100 uF across VM-GND after the PPK2 (later rig run, with Nic).

## Design implication for the capsule
A bulk capacitor at the bridge VM (tens of uF, low ESR). Otherwise the cells' internal resistance sees the 50 kHz pulsed current (0 in brake, coil current in drive): sag and extra loss.

## Test B, capsule dose pattern (20261130_013527_938478_duty_B_261102-1_r4)
10 s on / 60 s off, x10 per level, ramp 1.5 s, 600 Hz, carrier 50 kHz, VM 2.5 V.
Dose = flow integral from the block start to 10 s after it ends (ramp and sensor tail included); zero -2.27 uL/min removed.

| D | V_eff | uL per 10 s dose (n = 10) | range | first / last | steady flow (uL/min) |
|---|---|---|---|---|---|
| 0.40 | 1.0 V | 17.20 +- 0.07 | 17.09-17.30 (CV 0.4 %) | 17.30 / 17.29 | 104.6 +- 0.9 |
| 0.32 | 0.8 V | 11.49 +- 0.04 | 11.44-11.59 (CV 0.3 %) | 11.48 / 11.59 | 70.0 +- 0.4 |

- No drift over 23 min. Test C, 30 min earlier, gave 105 / 69 uL/min at the same D, so test C's fall with D is the duty, not drift.
- Battery current per dose: bounded only (< ~6 mA at D <= 0.4, from the supply readback); the PPK2 reads artifacts.

## Test A, equivalence: round 1 only (20261130_015934_075022_duty_A_261102-1_r4)
Design: 3 rounds x [plain drive (D = 1) with the supply at 0.6/0.8/1.0/1.2/1.5 V; duty drive at VM 2.5 V with
D 0.24-0.60 (same V_eff); D 0.40 at a 125 kHz carrier]. Round 1 at 20 Hz, rounds 2-3 at 600 Hz.
The run HUNG at block 28 (20 Hz D 0.60 -> 0 Hz, 02:10): the driver kept driving and the runner blocked on the
driver port. It ended at 02:37 when the driver USB was unplugged. Only round 1 (20 Hz) has data; 600 Hz did not run.
Fix in b893a59 (firmware v2 with watchdog, dashboard write timeout); not flashed yet.

Battery current: plain-drive blocks give true PPK2 currents (7.5-18.4 mA), which calibrate the RSD3305P readback
(readback = 1.044 x I_true - 3.88 mA, 1 mA steps, blind below ~3.7 mA true). Applied to the duty blocks:

| V_eff | D | I_batt measured | model D x I_coil(V_eff) | P from 2.5 V (plain at V_eff) | flow duty / plain (uL/min) |
|---|---|---|---|---|---|
| 0.6 V | 0.24 | < 3.7 mA | 1.8 mA | - | 0.6 / 1.3 (noise floor) |
| 0.8 V | 0.32 | < 3.7 mA | 3.1 mA | - | 1.6 / 1.6 |
| 1.0 V | 0.40 | 5.6 mA | 4.9 mA | 14.0 mW (12.3) | 2.7 / 2.5 |
| 1.2 V | 0.48 | 8.5 mA | 7.1 mA | 21.3 mW (17.6) | 4.2 / 4.0 |
| 1.5 V | 0.60 | 11.4 mA | 11.0 mA | 28.5 mW (27.6) | 6.1 / 6.8 |

- The duty drive acts as a near-lossless step-down: battery current = D x coil current within the readback's
  +-1 mA. Power is 3-21 % above plain drive at the same V_eff, about the measurement uncertainty.
- Flow at 20 Hz agrees within +-10 % at 0.8-1.5 V. The 600 Hz equivalence (the strong test) needs a rerun.

## Test A rerun on firmware v2 (20261130_024734_999086_duty_A_261102-1_r5, 02:47-03:22)
- Firmware v2 flashed on the rig (flash_driver_uf2.py), driver check passed, watchdog held D = 0.5 over 70 s.
- The run finished cleanly, all 86 blocks, no serial timeouts; the 20 Hz -> 0 Hz stop that hung r4 passed.
- BUT the pump delivered almost nothing: 600 Hz plain drive 0.5 / 1.0 / 1.7 / 2.5 / 3.6-5.9 uL/min at 0.6-1.5 V,
  against 105 uL/min at D 0.4 in tests C and B (01:28-01:59). Raw flow never above 11.5 uL/min. The flow zero
  moved from -1.4..-2.6 to +1.6 uL/min.
- The state changed between 01:59 and 02:47: the 27 min hang, then the cable swap and handling. Pump (gas) or
  flow sensor (bubble) is not yet known.
- In that weak state, duty = plain within noise (SD 0.3-0.4 uL/min) at 600 Hz:
  1.0 V 1.9 vs 1.7, 1.2 V 2.6-2.7 vs 2.5-2.6, 1.5 V 3.7 vs 3.6. The 125 kHz carrier at D 0.4 gives the same 1.9.
  NOT a valid healthy-pump equivalence: the 600 Hz test at ~100 uL/min flows is still owed.
