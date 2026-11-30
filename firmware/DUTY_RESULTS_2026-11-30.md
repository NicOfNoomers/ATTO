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

## Still running at the time of writing
Test A (duty vs RSD plain drive 0.6-1.5 V, interleaved 2.5 V references), done ~02:35.
