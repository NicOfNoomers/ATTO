"""Pinch-valve pressure control: the syringe motor squeezes a flex tube in a flow loop (NM, 23 Nov 2026).

Why: the syringe method adds volume to a closed line. The syringe fills and needs clears, releases pull
(suction: the -62 mbar undershoot that degraded 261030-1 on 2 Nov), and the flow sensor sees the syringe,
not the pump. NM's new loop keeps the pump flowing and throttles it instead:

    reservoir (outlet low) -> pump -> flow sensor -> pressure sensor -> FLEX TUBE (squeezed) -> reservoir (inlet high)

The same stepper, driver and firmware (syringe_v2) push the plunger onto the tube. More squeeze = more
resistance = more back-pressure: P ~ Q x R(squeeze). Fully closed = blocked outlet (maximum pressure).
Tube: ID 1/16 in (1.59 mm), thin wall. No mechanical limits or switch: the pressure sensor shows contact.

Sign convention (as the syringe): a + move pushes in (squeezes); squeeze = start position - position.
Steps in the config are FULL steps (x microsteps for the motor), as everywhere in pressure_control.

PinchController:
  - sampler thread: pressure at log_hz (offset = zero_sensor() with the pump off), filtered p and p_1s,
    pinch/pressure.csv, safety on every sample: above p_max (limit_mbar, at most 95 % of the sensor range),
    a saturated or stale sensor -> fault: the motor retracts retract_steps, on_fault(msg) (the runner stops).
  - find_touch(): with the pump running, retract start_retract_steps, take the baseline, then squeeze in
    touch_step steps until the pressure rises touch_mbar above it (twice in a row): touch = the squeeze one
    step before. Abort after max_search_steps.
  - go_open(): to touch - open_back_steps (or back to the start before a touch is known).
  - set_squeeze(s): to touch + s full steps (position mode), never past max_squeeze_steps.
  - hold(target): closed loop at quasi-steady state. Each hold_dt: error -> step = 0.7 x error / g, with g
    (mbar per full step) learned from the last moves (the gain grows steeply near closure); clamp to
    max_step; settled after hold_settle_s within tol. Returns why it stopped (settled / timeout / at_cap /
    cannot_reach: squeezing no longer raises the pressure).
  - close_until(stop_mbar): squeeze step by step until stop_mbar, a plateau (fully closed: the pump's
    blocked-outlet pressure), or the cap.
PinchPlant: simulated loop for tests (pump Q0(f) x (1 - P / Pmax(f)), slit resistance ~ 1/gap^3,
compliance lag, slow tube relaxation, sensor noise), usable with pressure_control.DummySyringe.

7 Dec 2026, feedback moves (NM: "the control must not rely on step counts"). The motor lost steps in runs because
pressure_control set 1500 counts/s for every move (standalone moves at 450 and 300 never lost one). Now:
  - every pinch move runs at pinch.move_sps (450), near the tube at near_tube_sps (300); HOLD 1 while the pinch runs;
  - with a flow reader (read_flow, uL/min) and Q0 (the open-tube flow at the current pump frequency: taken at the
    search baseline, at the open point by the runner, or at the start of a closing sweep):
      open  = retract in chunks until the flow is back to open_flow_frac x Q0, then open_margin_steps more;
      close = close_until also stops at close_flow_frac x Q0 (closed_by_flow);
      the return after a search or a stop is the same flow-based open (not a goto(0) by count);
    without a flow reader or a valid Q0 (pump off, other frequency) the count-based moves remain, but an open never
    moves forward;
  - stall check in close_until near the tube: a forward chunk that changes neither P nor Q while the previous chunk
    did -> suspected_stall, re-read, retry once slower; the lost counts shift the datum (squeeze, touch, back limit
    and cap stay physical); a repeat stops the sweep (reason suspected_stall).
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

clock = time.perf_counter

PINCH_DEFAULTS: Dict[str, Any] = {
    "touch_mbar": 3.0,            # rise above the open-tube baseline that marks contact
    "touch_step": 2,              # full steps per probe while searching
    "touch_settle_s": 0.4,
    "start_retract_steps": 0,     # full steps retracted before the search (clamped by back_limit_steps)
    "back_limit_steps": 0,        # HARD floor: the squeeze never goes below this (0 = the start position).
                                  # NM 23 Nov: the plunger starts just off the tube; further back it falls
                                  # off its stage. Every backward move (open, retract, fault) is clamped.
    "max_search_steps": 800,      # full steps of search before giving up (~18 mm at 0.023 mm/step; NM 23 Nov:
                                  # the plunger sits ~1.5 cm from the tube; the pressure limit is the guard)
    "max_squeeze_steps": 400,     # full steps past touch: hard cap (tube protection)
    "open_back_steps": 10,        # open position = touch - this
    "retract_steps": 40,          # full steps retracted on a fault
    "hold_tol_mbar": 2.0,
    "hold_tol_frac": 0.01,        # tolerance = max(hold_tol_mbar, frac x target): 300 mbar -> 3 mbar
    "hold_settle_s": 3.0,
    "hold_dt": 0.6,               # s between corrections
    "max_step": 6,                # full steps per correction
    "gain_init": 2.0,             # mbar per full step before anything is learned
    "gain_min": 0.05,
    "plateau_mbar": 0.5,          # close_until: less than this over plateau_n steps = fully closed
    "plateau_n": 8,
    "plateau_min_rise_mbar": 20.0,  # close_until: a plateau counts only this far above its start
    "log_hz": 25.0,
    "stale_s": 2.0,
    "move_timeout_s": 10.0,
    "max_move_counts": 800,      # motor counts per move command (long moves are chunked)
    "back_limit_pos": None,      # ABSOLUTE motor count of the hard back limit (syringe_v2 keeps its count in
                                  # EEPROM). Set: the floor no longer depends on where the last run left the
                                  # plunger; a start behind it is refused. None: the start position is the floor.
    "approach_steps": 0,          # full steps from the back limit moved at once before the fine touch search
                                  # (23 Nov: touch at ~530 steps from the limit; the 2-step search took ~160 s)
    "guard_stop_margin_mbar": 10.0, # position and closing moves stop this far below their stop pressure
    "guard_factor": 0.25,         # near closure: step = factor x remaining mbar / local gain
    "settle_window_s": 0.3,       # near closure: read in windows until two agree within settle_tol_mbar
    "settle_tol_mbar": 1.0,
    "settle_max_s": 4.0,
    # ---- 7 Dec 2026: feedback moves, not counts ----
    "move_sps": 450,              # motor counts/s for EVERY pinch move. pressure_control sets min(1500, 450 x microsteps)
                                  # for the syringe; at 1500 the pinch motor stalled and jittered under load in runs (one
                                  # counted 2730 steps without touching the tube). Standalone 450 and 300 never lost one.
    "near_tube_sps": 300,         # moves that reach within near_tube_steps of the touch, or past it (touch known)
    "near_tube_steps": 50,
    "hold_motor": True,           # HOLD 1 while the pinch runs (the rotor cannot slip between chunks); HOLD 0 at close
    "open_flow_frac": 0.90,       # open: retract until the flow is back to this fraction of Q0 ...
    "open_margin_steps": 20,      # ... then this many full steps further back
    "open_chunk_steps": 5,        # full steps per retract chunk while opening by flow
    "close_flow_frac": 0.05,      # close_until: closed when the flow falls to this fraction of Q0
    # 8 Dec 2026 continuous closing sweep (pinch_pq uses it when close_mode is "push"; see push_until)
    "close_mode": "step",         # "step" (close_until) | "push" (push_until: constant velocity, live P and flow)
    "push_sps": 16,               # counts/s during the push (16 = 1 full step/s at 16 microsteps); max 300
    "push_dt_s": 0.05,            # read/log interval during the push
    "push_refresh_s": 0.5,        # V<sps> re-sent this often (syringe_v2 stops 2 s after the last command)
    "push_close_n": 3,            # closed_by_flow after this many reads in a row at or below close_flow_frac x Q0
    "push_stall_s": 1.5,          # no position change for this long while pushing = suspected stall
    "push_lead_steps": 2.0,       # the push starts this many full steps before touch
    "flow_window_s": 0.5,         # one flow reading = the mean over this window (read after the pressure settled)
    "q0_measure_s": 2.0,          # Q0 averaged over this long when the controller takes it itself
    "q0_min_ul_min": 10.0,        # |Q0| below this: flow criteria off (pump not running), count-based moves as before
    "stall_check": True,          # close_until near the tube: a forward chunk that changes neither P nor Q ...
    "stall_min_pred_mbar": 3.0,   # ... when the last changing chunk predicts at least this rise for it ...
    "stall_frac": 0.25,           # ... and both changes stay below this fraction of their prediction
    "stall_retry_sps": 150,       # the chunk is retried once at this speed; no change again -> the sweep stops
}


def pinch_cfg(pcfg: Dict[str, Any]) -> Dict[str, Any]:
    return {**PINCH_DEFAULTS, **{k: v for k, v in (pcfg.get("pinch") or {}).items()}}


class PinchController:
    def __init__(self, cfg: Dict[str, Any], syr, read_sensor: Callable[[], Tuple[bool, float]],
                 sensor_range: Tuple[float, float] = (-344.74, 344.74), run_dir: Optional[str] = None,
                 on_fault: Callable[[str], None] = lambda msg: None,
                 emit: Callable[[str, Any], None] = lambda k, m: None, microsteps: int = 1,
                 read_flow: Optional[Callable[[], Tuple[bool, float]]] = None,
                 pump_hz: Optional[Callable[[], float]] = None):
        self.cfg = cfg                                  # merged pressure config (motor counts)
        self.pc = pinch_cfg(cfg)
        self.syr, self.read_sensor, self.sensor_range = syr, read_sensor, tuple(sensor_range)
        self.read_flow = read_flow                      # (ok, uL/min) of the loop's flow sensor; None = counts only
        self.pump_hz = pump_hz                          # current drive frequency: Q0 belongs to one frequency
        self.q0: Optional[float] = None                 # open-tube flow (uL/min) at q0_hz
        self.q0_hz: Optional[float] = None
        self._open_ok = False                           # opened by flow and nothing moved forward since
        self._sps: Optional[int] = None                 # motor speed last set
        self.lost_counts = 0                            # counts taken as lost by the stall check (datum shifts)
        self.run_dir, self.on_fault, self.emit = run_dir, on_fault, emit
        self.m = max(1, int(microsteps))
        self.p_max = min(float(cfg.get("limit_mbar", 300.0)), 0.95 * float(self.sensor_range[1]))
        self.p_min = float(cfg.get("min_mbar", -60.0))
        self.lock = threading.Lock()
        self.mlock = threading.RLock()                  # one motor move at a time (sampler retracts too)
        self.mode = "idle"
        self.target = float("nan")
        self.fault_msg: Optional[str] = None
        self.offset = 0.0
        self.p = float("nan")
        self.p_1s = float("nan")
        self.raw = float("nan")
        self.blocked = None                             # syringe-controller field the dashboard reads
        self.sensor_obj = None
        self.t0: Optional[float] = None
        self.t_last_sample = clock()
        self.start_pos: Optional[int] = None
        self.touch: Optional[int] = None                # squeeze (motor counts) at contact
        self.gain = float(self.pc["gain_init"])         # mbar per FULL step
        self.pmap: List[Tuple[float, float]] = []       # (steps past touch, mbar) from the last closing sweep
        self.qmap: List[Tuple[float, float, float]] = []  # (steps past touch, mbar, uL/min) of the same sweep
        self.back_limit = int(round(float(self.pc["back_limit_steps"]) * self.m))   # squeeze floor (counts)
        self.min_squeeze_seen = 0                       # for the record: the lowest squeeze ever commanded
        self.g_hist: List[float] = []                   # last two local gains, for the growth ratio
        self.g_ratio: Optional[float] = None            # gain growth per step near closure
        self.g_local: Optional[float] = None            # last measured local gain (mbar per full step), kept
                                                        # across position points (23 Nov rig: each point started
                                                        # with a full step and +9 -> +10 jumped 247 -> 328 mbar)
        self.plot_buf: deque = deque(maxlen=6000)       # (t, p, target) for the live plot
        self.hist: deque = deque(maxlen=20000)          # (t, p, squeeze)
        self._win: deque = deque(maxlen=200)
        self.events: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._csv = None
        self._writer = None

    # ---- life cycle ----
    def open(self):
        self.syr.open()
        # 23 Nov: the motor's count is only known once the firmware has reported it (POS? / stream); reading
        # it right after opening gives 0 (the driver's initial value) while the rig sat at 27133. A wrong start
        # would put the back limit in the wrong place, so ask until it answers, or refuse to start.
        if hasattr(self.syr, "query_position"):
            got = None
            for _ in range(8):                         # the Uno resets on connect: ~2 s before it answers
                got = self.syr.query_position()
                if got is not None:
                    break
                time.sleep(0.5)
            if got is None:
                raise RuntimeError("pinch: the syringe motor does not report its position (POS?): refusing to "
                                   "start, the back limit would be unknown")
            time.sleep(0.3)
            again = self.syr.query_position()
            if again is None or again != got:
                raise RuntimeError(f"pinch: the motor position is not stable at start ({got} then {again}): "
                                   f"refusing to start")
        self.start_pos = self.syr.position()
        blp = self.pc.get("back_limit_pos")
        if blp is not None:
            # position counts DOWN as the plunger goes in; behind the limit = a larger count
            if self.start_pos > int(blp):
                raise RuntimeError(f"pinch: the plunger (count {self.start_pos}) is BEHIND the back limit {int(blp)}: "
                                   f"refusing to start")
            self.back_limit = self.start_pos - int(blp)            # <= 0: the floor lies behind the start
        # 7 Dec 2026: the pinch's own speed, sent explicitly (the firmware keeps a SPEED from an earlier session when
        # the Uno did not reset, and SyringeV2.open() only sends a speed that differs from 450)
        if not self._apply_speed(float(self.pc["move_sps"]), force=True) and getattr(self.syr, "protocol", "") == "v2":
            raise RuntimeError(f"pinch: the motor did not confirm SPEED {int(self.pc['move_sps'])}: refusing to start "
                               f"(it could still run at 1500 counts/s, which loses steps under load)")
        if self.pc.get("hold_motor", True):
            self._set_hold(True)
        if self.run_dir:
            d = os.path.join(self.run_dir, "pinch")
            os.makedirs(d, exist_ok=True)
            self._csv = open(os.path.join(d, "pressure.csv"), "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._csv)
            self._writer.writerow(["t_s", "p_mbar", "p_raw_mbar", "target_mbar", "squeeze_steps", "mode"])

    def start(self, t0: float):
        self.t0 = t0
        self._event("start", f"p_max {self.p_max:g} mbar, microsteps {self.m}, start position {self.start_pos} "
                             f"(= back limit + {self.back_limit} counts), protocol {getattr(self.syr, 'protocol', '?')}")
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def close(self):
        """Open the pinch (pressure off the loop), stop the sampler, close files and the motor."""
        try:
            if self.mode != "fault":
                self.go_open()
        except Exception:
            pass
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.pc.get("hold_motor", True):
            self._set_hold(False)
        try:
            self.syr.close()
        finally:
            if self._csv is not None:
                self._csv.close()
            if self.run_dir:
                try:
                    with open(os.path.join(self.run_dir, "pinch", "events.json"), "w", encoding="utf-8") as f:
                        json.dump(self.events, f, indent=1)
                except Exception:
                    pass

    def zero_sensor(self, seconds: float = 2.0) -> float:
        """With the pump OFF and the pinch open: the mean raw reading becomes the offset."""
        vals = []
        t_end = clock() + seconds
        while clock() < t_end:
            ok, v = self.read_sensor()
            if ok and v is not None and v == v:
                vals.append(float(v))
            time.sleep(0.02)
        if not vals:
            raise RuntimeError("no pressure readings")
        self.offset = sum(vals) / len(vals)
        self._event("zero_sensor", f"offset {self.offset:.3f} mbar")
        return self.offset

    # ---- state ----
    def squeeze(self) -> int:
        return (self.start_pos or 0) - self.syr.position()

    def squeeze_full(self) -> float:
        return self.squeeze() / self.m

    def past_touch_full(self) -> Optional[float]:
        return None if self.touch is None else (self.squeeze() - self.touch) / self.m

    def note(self, kind: str, detail: str = ""):
        self._event(kind, detail)

    def _event(self, kind: str, detail: str):
        t = (clock() - self.t0) if self.t0 is not None else 0.0
        self.events.append({"t_s": round(t, 3), "event": kind, "detail": detail})

    def status(self) -> Dict[str, Any]:
        return {"mode": self.mode, "target": self.target, "p": self.p, "p_1s": self.p_1s, "fault": self.fault_msg,
                "p_max": self.p_max, "p_min": self.p_min, "pos": self.syr.position(),
                "squeeze_steps": round(self.squeeze_full(), 2), "touch_steps": None if self.touch is None
                else round(self.touch / self.m, 2), "gain_mbar_step": round(self.gain, 3), "pinch": True,
                "stale": (clock() - self.t_last_sample) > float(self.pc["stale_s"]),
                "back_limit_steps": self.back_limit / self.m, "min_squeeze_seen": self.min_squeeze_seen / self.m,
                # fields the dashboard's pressure panel reads for the syringe controller
                "settled": False, "protocol": getattr(self.syr, "protocol", "?"), "microsteps": self.m,
                "resolution_mbar": None, "limit_source": "pinch limit_mbar / 95 % of the sensor range",
                "blocked": None, "remaining_pull": max(0, self.squeeze() - self.back_limit),
                "backlash_steps": 0.0, "drift_mbar_s": 0.0, "gain_push_mbar_step": round(self.gain, 3),
                "gain_pull_mbar_step": round(self.gain, 3),
                "q0_ul_min": self.q0, "q0_hz": self.q0_hz, "move_sps": self._sps,
                "lost_counts": self.lost_counts}

    def settled(self) -> bool:
        return False

    def window_stats(self, t_from: float, t_to: float) -> Dict[str, Any]:
        rows = [h for h in list(self.hist) if t_from <= h[0] <= t_to]
        if len(rows) < 2:
            return {"n": len(rows)}
        ps = [r[1] for r in rows]
        mean = sum(ps) / len(ps)
        sd = math.sqrt(sum((x - mean) ** 2 for x in ps) / (len(ps) - 1))
        return {"n": len(rows), "p_mean": mean, "p_sd": sd, "p_start": ps[0], "p_end": ps[-1],
                "squeeze_steps": rows[-1][2] / self.m}

    # ---- sampler and safety ----
    def _sample_loop(self):
        dt = 1.0 / max(1.0, float(self.pc["log_hz"]))
        ema = None
        lo, hi = self.sensor_range
        while not self._stop.is_set():
            t = clock()
            try:
                ok, raw = self.read_sensor()
            except Exception as e:  # noqa: BLE001
                ok, raw = False, None
                self._event("sensor_error", str(e))
            if ok and raw is not None and raw == raw:
                raw = float(raw)
                p = raw - self.offset
                ema = p if ema is None else 0.5 * ema + 0.5 * p
                self.t_last_sample = t
                with self.lock:
                    self.raw, self.p = raw, ema
                    self._win.append((t, p))
                    while self._win and t - self._win[0][0] > 1.0:
                        self._win.popleft()
                    self.p_1s = sum(x[1] for x in self._win) / len(self._win)
                t_s = t - (self.t0 or t)
                sq = self.squeeze()
                self.hist.append((t_s, p, sq))
                self.plot_buf.append((t_s, p, self.target if self.mode == "hold" else float("nan")))
                if self._writer is not None:
                    self._writer.writerow([f"{t_s:.4f}", f"{p:.3f}", f"{raw:.3f}",
                                           "" if self.target != self.target else f"{self.target:.2f}",
                                           f"{sq / self.m:.2f}", self.mode])
                if self.mode != "fault":
                    if raw >= 0.99 * hi or raw <= 0.99 * lo:
                        self._fault(f"pressure sensor saturated ({raw:.1f} mbar raw)")
                    elif p > self.p_max:
                        self._fault(f"pressure {p:.1f} mbar above the {self.p_max:g} mbar limit")
            elif self.mode != "fault" and t - self.t_last_sample > float(self.pc["stale_s"]):
                self._fault(f"no pressure reading for {t - self.t_last_sample:.1f} s")
            time.sleep(max(0.0, dt - (clock() - t)))

    def _fault(self, msg: str):
        with self.lock:
            if self.mode == "fault":
                return
            self.mode, self.fault_msg = "fault", msg
        self._event("fault", msg)
        try:
            with self.mlock:
                back = min(int(self.pc["retract_steps"]) * self.m, max(0, self.squeeze() - self.back_limit))
                if back > 0:
                    self.syr.move(-back, timeout_s=float(self.pc["move_timeout_s"]))
        except Exception as e:  # noqa: BLE001
            self._event("fault_retract_failed", str(e))
        try:
            self.on_fault(msg)
        except Exception:
            pass

    # ---- motion ----
    def _check(self):
        if self.mode == "fault":
            raise RuntimeError(f"pinch control in fault: {self.fault_msg}")

    # ---- 7 Dec 2026: speed, hold, flow ----
    def _apply_speed(self, sps: float, force: bool = False) -> bool:
        """Motor speed for the next moves (counts/s). syr.set_speed (v2: 'SPEED n', confirmed) if it has one, else the
        attribute move_sps. Sent only when it changes. False if the motor did not confirm."""
        sps = int(round(max(1.0, float(sps))))
        if sps == self._sps and not force:
            return True
        f = getattr(self.syr, "set_speed", None)
        try:
            ok = bool(f(sps)) if callable(f) else True
            if not callable(f):
                self.syr.move_sps = sps
        except Exception as e:  # noqa: BLE001
            self._event("speed_failed", f"{sps} counts/s: {e}")
            return False
        if ok:
            self._sps = sps
        else:
            self._event("speed_not_confirmed", f"{sps} counts/s")
        return ok

    def _set_hold(self, on: bool):
        f = getattr(self.syr, "set_hold", None)
        if not callable(f):
            return
        try:
            f(bool(on))
            self._event("motor_hold", "on" if on else "off")
        except Exception as e:  # noqa: BLE001
            self._event("motor_hold_failed", f"{on}: {e}")

    def _chunk_sps(self, c: int) -> float:
        """move_sps; near_tube_sps when the chunk reaches within near_tube_steps of the touch or past it."""
        v = float(self.pc["move_sps"])
        nt = self.pc.get("near_tube_sps")
        if self.touch is not None and nt:
            far = max(self.squeeze(), self.squeeze() + c)
            if far >= self.touch - int(round(float(self.pc["near_tube_steps"]) * self.m)):
                v = min(v, float(nt))
        return v

    def _q_mean(self, seconds: float) -> Optional[float]:
        """Mean flow (uL/min) over `seconds` (at least one reading); None without a reader or a valid reading."""
        if self.read_flow is None:
            return None
        t_end = clock() + max(0.0, float(seconds))
        vals = []
        while True:
            try:
                ok, v = self.read_flow()
            except Exception:  # noqa: BLE001
                ok, v = False, None
            if ok and v is not None and v == v:
                vals.append(float(v))
            if clock() >= t_end:
                break
            time.sleep(0.05)
        return sum(vals) / len(vals) if vals else None

    def set_q0(self, q: Optional[float], hz: Optional[float] = None, src: str = ""):
        """The open-tube flow (uL/min) at drive frequency hz (default: the current one). The runner calls it with
        the open point's mean flow; the controller takes it itself at the search baseline or a sweep start."""
        if q is None or q != q:
            return
        if hz is None and self.pump_hz is not None:
            try:
                hz = float(self.pump_hz() or 0)
            except Exception:  # noqa: BLE001
                hz = None
        self.q0, self.q0_hz = float(q), hz
        self._event("q0", f"{q:.1f} uL/min at {hz} Hz ({src})")

    def _q0_valid(self) -> Optional[float]:
        """Q0 if the flow criteria can be used now: a reader, |Q0| >= q0_min, the pump running at Q0's frequency."""
        if self.read_flow is None or self.q0 is None or abs(self.q0) < float(self.pc["q0_min_ul_min"]):
            return None
        if self.pump_hz is not None:
            try:
                hz = float(self.pump_hz() or 0)
            except Exception:  # noqa: BLE001
                return None
            if hz <= 0 or (self.q0_hz is not None and abs(hz - float(self.q0_hz)) > 0.5):
                return None
        return self.q0

    def _take_q0(self, src: str) -> Optional[float]:
        """Measure Q0 here (tube open, pump running) unless a valid one is known."""
        if self.read_flow is None or self._q0_valid() is not None:
            return self._q0_valid()
        q = self._q_mean(float(self.pc["q0_measure_s"]))
        if q is not None and abs(q) >= float(self.pc["q0_min_ul_min"]):
            self.set_q0(q, src=src)
        else:
            self._event("q0_unavailable", f"{src}: flow {q} uL/min")
        return self._q0_valid()

    def _open_by_flow(self, why: str) -> Optional[bool]:
        """Retract in open_chunk_steps chunks until the flow is back to open_flow_frac x Q0 (confirmed by a re-read),
        then open_margin_steps more; never behind the back limit (_move_full clamps). Returns None when the flow
        criterion cannot be used (no reader, no valid Q0, pump off or at another frequency: the caller falls back to
        counts), True when open, False when the back limit came first (open_not_reached; it stays there)."""
        q0 = self._q0_valid()
        if q0 is None:
            return None
        pc = self.pc
        frac, win = float(pc["open_flow_frac"]), float(pc["flow_window_s"])
        q = self._q_mean(win)
        if q is None:
            return None
        s_start = self.squeeze()
        while True:
            if q / q0 >= frac:
                q2 = self._q_mean(win)                 # one high reading (a pulse) must not end the retract
                if q2 is None or q2 / q0 >= frac:
                    q = q if q2 is None else q2
                    break
                q = q2
            if self._q0_valid() is None:               # the pump stopped or changed frequency meanwhile
                self._event("open_flow_lost", f"{why}: the flow criterion became unusable after "
                                              f"{(s_start - self.squeeze()) / self.m:.1f} full steps back")
                return None
            if self._move_full(-float(pc["open_chunk_steps"])) == 0:
                where = ("at the back limit" if self.squeeze() <= self.back_limit
                         else "and the motor did not move (move_failed?)")
                self._event("open_not_reached", f"{why}: flow {q:.1f} uL/min = {100 * q / q0:.0f} % of Q0 {q0:.1f} "
                                                f"{where} (squeeze {self.squeeze_full():.1f} full steps, "
                                                f"{(s_start - self.squeeze()) / self.m:.1f} back)")
                self._open_ok = False
                return False
            self._settled_p()
            q = self._q_mean(win)
            if q is None:
                self._event("open_flow_lost", f"{why}: no flow reading")
                return None
        s_edge = self.squeeze()
        self._move_full(-float(pc["open_margin_steps"]))
        self._event("open_by_flow", f"{why}: flow {q:.1f} uL/min = {100 * q / q0:.0f} % of Q0 {q0:.1f} after "
                                    f"{(s_start - s_edge) / self.m:.1f} full steps back, then "
                                    f"{(s_edge - self.squeeze()) / self.m:.1f} more (margin); squeeze "
                                    f"{self.squeeze_full():.1f} full steps")
        self._open_ok = True
        return True

    def _lost(self, counts: int, why: str):
        """Counts the motor reported but did not move (stall): shift the datum, so that squeeze(), the touch, the back
        limit, the cap and the map stay physical. Position counts DOWN as the plunger goes in."""
        if counts <= 0:
            return
        with self.mlock:
            self.start_pos = (self.start_pos or 0) - int(counts)
            self.lost_counts += int(counts)
        self._event("datum_shift", f"{why}: {counts} counts ({counts / self.m:.2f} full steps) taken as lost; squeeze "
                                   f"now {self.squeeze_full():.2f} full steps, {self.lost_counts} counts lost in total")

    def _move_full(self, n_full: float, sps: Optional[float] = None) -> int:
        """Relative move in full steps (+ = squeeze), capped at max_squeeze_steps past touch, never behind the back
        limit. Returns counts moved. Speed: sps if given, else move_sps / near_tube_sps (7 Dec: not the 1500 that
        pressure_control sets for the syringe).

        7 Dec 2026 (r6): the back-limit clamp was computed once, BEFORE the motor lock. A teardown go_open() in
        another thread computed its own move while the run thread's return was still running; both executed and the
        plunger went 1334 full steps behind the back limit. Now the whole move holds the lock and every chunk is
        clamped against the live position, so concurrent moves can never pass the floor or the cap."""
        self._check()
        n = int(round(n_full * self.m))
        if n == 0:
            return 0
        # 23 Nov: the v1 driver waits at most min(timeout, 3 ms/count + 1 s) for DONE and cannot stop a move,
        # so a long move (e.g. back to the start from 800 steps = 12800 counts) is sent in chunks that each finish
        # well inside their wait; a failed chunk ends the move.
        chunk = max(1, int(self.pc["max_move_counts"]))
        done = 0
        with self.mlock:
            while done != n:
                if self.mode == "fault" and n > 0:
                    break
                c = max(-chunk, min(chunk, n - done))
                if c < 0:                              # never behind the back limit, on the LIVE position
                    c = max(c, -max(0, self.squeeze() - self.back_limit))
                elif self.touch is not None:           # never past the squeeze cap
                    cap = self.touch + int(self.pc["max_squeeze_steps"]) * self.m
                    c = min(c, cap - self.squeeze())
                if c == 0:
                    break
                v = float(sps) if sps else self._chunk_sps(c)
                self._apply_speed(v)
                ok = self.syr.move(c, timeout_s=1.5 * abs(c) / max(1.0, float(self._sps or v)) + 2.0)
                if not ok:
                    self._event("move_failed", f"chunk {c} counts after {done} of {n}")
                    break
                done += c
                if c > 0:
                    self._open_ok = False
        self.min_squeeze_seen = min(self.min_squeeze_seen, self.squeeze())
        return done

    def _goto_squeeze(self, counts: int, backward_only: bool = False) -> int:
        with self.mlock:                               # target -> delta on the live position (7 Dec r6)
            d = counts - self.squeeze()
            if backward_only and d > 0:
                return 0
            return self._move_full(d / self.m)

    # ---- manual control from the dashboard's pressure panel (4 Dec 2026) ----
    # A Manual session with pressure.mode "pinch" called the syringe controller's API on this class and crashed
    # ("no attribute manual_velocity"). Same signs as the syringe: + = push in = squeeze. Hand moves have no
    # back-limit clamp (the operator watches the slider); forward hand moves keep the max_squeeze cap past touch
    # once touch is known, unless 'No limits' (unlimited) is ticked. In fault, only backward moves are allowed.
    def _manual_ok(self, direction: int):
        if self.mode not in ("idle", "fault"):
            raise RuntimeError("stop the pinch control (idle) before moving by hand")
        if self.mode == "fault" and direction > 0:
            raise RuntimeError(f"pinch control in fault ({self.fault_msg}): only backward (open) moves by hand")

    def _manual_cap(self, counts: int, unlimited: bool) -> int:
        if counts > 0 and self.touch is not None and not unlimited:
            cap = self.touch + int(self.pc["max_squeeze_steps"]) * self.m
            counts = min(counts, max(0, cap - self.squeeze()))
        return counts

    def idle(self):
        with self.lock:
            if self.mode != "fault":
                self.mode = "idle"
        try:
            self.syr.stop()
        except Exception:
            pass

    def manual_velocity(self, sps: float):
        """Hold-to-move (v2 firmware): sps counts/s, + = squeeze, 0 = stop. The firmware stops by itself 2 s after
        the last command. The over-limit fault still stops the motor (sampler)."""
        if getattr(self.syr, "protocol", "") != "v2":
            raise RuntimeError("hold-to-move needs the v2 firmware; use the jog buttons")
        if not sps:
            try:
                self.syr.stop()
            finally:
                self._event("manual_stop", f"pos {self.syr.position()}, squeeze {self.squeeze_full():.2f} steps")
            return
        d = 1 if sps > 0 else -1
        self._manual_ok(d)
        if d > 0 and self.touch is not None and self._manual_cap(1, False) <= 0:
            raise RuntimeError("at the squeeze cap past touch: hold-to-move forward refused")
        if d > 0:
            self._open_ok = False
        self.syr.set_velocity(sps)

    def jog(self, steps: int, unlimited: bool = False) -> bool:
        """Move by `steps` motor counts (+ = squeeze). unlimited: no squeeze cap past touch."""
        d = 1 if steps > 0 else -1
        self._manual_ok(d)
        n = self._manual_cap(int(steps), unlimited)
        if n == 0:
            raise RuntimeError("at the squeeze cap past touch (tick 'No limits' to move anyway)")
        if n > 0:
            self._open_ok = False
        with self.mlock:
            ok = self.syr.move(n, timeout_s=max(10.0, abs(n) / 300.0 + 5.0))
        self.min_squeeze_seen = min(self.min_squeeze_seen, self.squeeze())
        self._event("jog" + ("_unlimited" if unlimited else ""),
                    f"{n} counts, ok {ok}, pos {self.syr.position()}, squeeze {self.squeeze_full():.2f} steps")
        return ok

    def reset_fault(self):
        with self.lock:
            if self.mode == "fault":
                self.mode = "idle"
                self.fault_msg = None
        self._event("fault_reset", "")

    def set_target(self, *a, **k):
        raise RuntimeError("pressure targets are not available for the pinch head in a manual session "
                           "(use a pinch_pq block)")

    def release(self, *a, **k):
        raise RuntimeError("release is not available for the pinch head: move back by hand (jog / hold-to-move)")

    def set_position(self, *a, **k):
        raise RuntimeError("set position is not available for the pinch head: the start position is the datum")

    def _p_mean(self, seconds: float) -> float:
        t_end = clock() + seconds
        vals = []
        while clock() < t_end:
            p = self.p
            if p == p:
                vals.append(p)
            time.sleep(0.04)
        return sum(vals) / len(vals) if vals else float("nan")

    def find_touch(self, stopped: Callable[[], bool] = lambda: False) -> Optional[float]:
        """Pump running. Returns the touch squeeze in full steps (None if stopped or not found)."""
        pc = self.pc
        self.mode = "search"
        self.g_local, self.g_hist, self.g_ratio = None, [], None
        self._move_full(-float(pc["start_retract_steps"]))
        appr = float(pc.get("approach_steps") or 0)
        if appr > 0:
            goal = self.back_limit + int(round(appr * self.m))      # squeeze counts
            if self.squeeze() < goal:
                # 7 Dec 2026 (r6): the approach was one blind move. The slider stays where the plunger left it (no
                # return spring), so touch moved to ~80 steps while the approach drove on to 1650 against a closed
                # tube (dead-head 108 mbar) and the motor lost steps at the stop. Now: chunks, and the first pressure
                # rise ends the approach and IS the touch (resolution = approach_chunk_steps).
                step = max(1, int(pc.get("approach_chunk_steps", 8)))
                self._event("approach", f"to {appr:g} full steps from the back limit, {step}-step chunks, "
                                        f"stops at a {pc['touch_mbar']:g} mbar rise")
                p_a = self._p_mean(1.0)
                self._take_q0("search baseline")      # 7 Dec: the return after a search opens by flow
                while self.squeeze() < goal and not stopped():
                    before = self.squeeze()
                    self._move_full(min(step * self.m, goal - before) / self.m)
                    if self.squeeze() == before:
                        break                          # capped or refused: no progress
                    p = self._p_mean(float(pc["touch_settle_s"]))
                    if p - p_a >= float(pc["touch_mbar"]):
                        # r7 (7 Dec): one 0.4 s transient (a pump pulse or bubble, 7.8 mbar at squeeze 136, gone on
                        # the next sample) was taken as the touch. Confirm like the fine search (2 hits): re-read
                        # without moving; a rise that does not persist is logged and the approach goes on.
                        p2 = self._p_mean(max(0.4, float(pc["touch_settle_s"])))
                        if p2 - p_a < float(pc["touch_mbar"]):
                            self._event("approach_transient", f"{p:.1f} mbar at squeeze {self.squeeze() / self.m:.1f}, "
                                                              f"gone on the re-read ({p2:.1f}); baseline {p_a:.1f}")
                            continue
                        self.touch = before
                        self._event("touch", f"at squeeze {self.touch / self.m:.1f} full steps (approach chunk, "
                                             f"confirmed); baseline {p_a:.1f} mbar, now {p:.1f} then {p2:.1f} mbar")
                        self.mode = "idle"
                        return self.touch / self.m
                if stopped():
                    self._event("search_stopped", f"during the approach at squeeze {self.squeeze() / self.m:.1f}")
                    try:
                        self._open_by_flow("search stopped")   # by flow only; no count-based return here (as before)
                    except Exception as e:  # noqa: BLE001
                        self._event("return_failed", str(e))
                    self.mode = "idle"
                    return None
        time.sleep(1.0)
        p0 = self._p_mean(1.5)
        self._take_q0("search baseline")
        hits, moved = 0, 0
        while moved < int(pc["max_search_steps"]) and not stopped():
            self._move_full(float(pc["touch_step"]))
            moved += int(pc["touch_step"])
            p = self._p_mean(float(pc["touch_settle_s"]))
            hits = hits + 1 if p - p0 >= float(pc["touch_mbar"]) else 0
            if hits >= 2:
                self.touch = self.squeeze() - 2 * int(pc["touch_step"]) * self.m
                self._event("touch", f"at squeeze {self.touch / self.m:.1f} full steps; baseline {p0:.1f} mbar, "
                                     f"now {p:.1f} mbar")
                self.mode = "idle"
                return self.touch / self.m
        # NM 23 Nov: no touch -> go back to where the search started (never behind the back limit).
        # 7 Dec: by flow when it can (retract until the flow is back + margin), else by count as before.
        self._event("search_stopped" if stopped() else "touch_not_found",
                    f"{moved} full steps searched, baseline {p0:.1f} mbar; back (by flow if possible)")
        try:
            if self._open_by_flow("return after the search") is None:
                self._goto_squeeze(max(self.back_limit, 0))
        except Exception as e:  # noqa: BLE001
            self._event("return_failed", str(e))
        self.mode = "idle"
        return None

    def go_open(self):
        """Open the tube. 7 Dec 2026: by flow (retract until the flow is back to open_flow_frac x Q0, then
        open_margin_steps more) when a flow reader and a Q0 for the running frequency exist; nothing to do when it was
        opened by flow and nothing moved forward since; otherwise by count (touch - open_back_steps, or the start)
        but never forward (an open only retracts)."""
        self._check()
        self.mode = "open"
        self.target = float("nan")
        try:
            if self._open_ok:
                return
            if self._open_by_flow("open") is None:
                goal = self.touch - int(self.pc["open_back_steps"]) * self.m if self.touch is not None else 0
                self._goto_squeeze(goal, backward_only=True)
        finally:
            if self.mode != "fault":
                self.mode = "idle"

    def set_squeeze(self, steps_past_touch: float):
        if self.touch is None:
            raise RuntimeError("set_squeeze needs the touch point (find_touch first)")
        s = max(-float(self.pc["open_back_steps"]), min(float(steps_past_touch), float(self.pc["max_squeeze_steps"])))
        self.mode = "position"
        self._goto_squeeze(self.touch + int(round(s * self.m)))

    def _map_lookup(self, target: float) -> Tuple[Optional[float], Optional[float]]:
        """From the last closing sweep (pmap: (steps past touch, mbar)): the squeeze where the pressure first
        reaches target, and the local gain there (mbar per full step)."""
        pts = sorted(self.pmap)
        for (s0, p0), (s1, p1) in zip(pts, pts[1:]):
            if p0 <= target <= p1 and p1 > p0 and s1 > s0:
                return s0 + (target - p0) * (s1 - s0) / (p1 - p0), (p1 - p0) / (s1 - s0)
        return None, None

    def _map_gain(self, s_past: float) -> Optional[float]:
        pts = sorted(self.pmap)
        if len(pts) < 2:
            return None
        for (s0, p0), (s1, p1) in zip(pts, pts[1:]):
            if s0 <= s_past <= s1 and s1 > s0:
                return (p1 - p0) / (s1 - s0)
        (s0, p0), (s1, p1) = (pts[0], pts[1]) if s_past < pts[0][0] else (pts[-2], pts[-1])
        return (p1 - p0) / (s1 - s0) if s1 > s0 else None

    def _adaptive_step(self, p: float, stop: float, g: Optional[float], step_max: float,
                       r: Optional[float] = None) -> float:
        """Full steps for the next move toward stop, at least one motor count, at most step_max.
        Near closure the gain grows step by step (23 Nov rig, 520 Hz: x1.5-3 per step; 167 -> 247 -> > 328 mbar),
        so with a growth ratio r per step the predicted rise over s steps is g (r^s - 1) / ln r, and s is chosen
        so that rise = guard_factor x the remaining pressure. Without r: s = factor x remaining / g."""
        if g is None or g <= 0:
            return step_max
        budget = float(self.pc["guard_factor"]) * (stop - p)
        if budget <= 0:
            return 1.0 / self.m
        if r is not None and r > 1.05:
            lr = math.log(min(r, 6.0))
            s = math.log(1.0 + budget * lr / g) / lr
        else:
            s = budget / g
        return max(1.0 / self.m, min(step_max, s))

    def _settled_p(self) -> float:
        """Pressure after it has stopped rising: windows of settle_window_s until two agree within
        settle_tol_mbar, at most settle_max_s (23 Nov sim: reading too early under-reads, the next step overshoots)."""
        pc = self.pc
        t_end = clock() + float(pc["settle_max_s"])
        prev = self._p_mean(float(pc["settle_window_s"]))
        while clock() < t_end:
            cur = self._p_mean(float(pc["settle_window_s"]))
            if abs(cur - prev) <= float(pc["settle_tol_mbar"]):
                return cur
            prev = cur
        return prev

    def _note_gain(self, g_new: float):
        """Keep the last two local gains (per full step) for the growth ratio r = g_new / g_old."""
        if g_new <= 0:
            return
        self.g_hist.append(g_new)
        self.g_hist = self.g_hist[-2:]
        if len(self.g_hist) == 2 and self.g_hist[0] > 0:
            self.g_ratio = max(1.0, self.g_hist[1] / self.g_hist[0])

    def set_squeeze_guarded(self, steps_past_touch: float, stop_mbar: float,
                            stopped: Callable[[], bool] = lambda: False) -> Tuple[bool, float]:
        """Go to touch + steps (position mode) in small adaptive moves, watching the pressure; stops short when
        the pressure reaches stop_mbar - guard margin. Returns (reached, pressure)."""
        if self.touch is None:
            raise RuntimeError("set_squeeze_guarded needs the touch point")
        pc = self.pc
        stop = min(stop_mbar, self.p_max - 5.0) - float(pc["guard_stop_margin_mbar"])
        goal = int(round(self.touch + max(-float(pc["open_back_steps"]),
                                          min(float(steps_past_touch), float(pc["max_squeeze_steps"]))) * self.m))
        self.mode = "position"
        if goal <= self.squeeze():                      # backward: no pressure risk
            self._goto_squeeze(goal)
            return True, self._p_mean(0.3)
        p_prev, s_prev = self._settled_p(), self.squeeze_full()
        g = self.g_local
        while self.squeeze() < goal and not stopped():
            if self.mode == "fault":
                return False, self.p_1s
            if p_prev >= stop:
                self._event("guard_stop", f"{p_prev:.1f} mbar >= {stop:.1f} at {self.past_touch_full():.2f} steps past touch")
                return False, p_prev
            # no gain known yet and already above half the stop: creep (quarter steps) until one is measured
            step_max = 0.25 if (g is None and p_prev > 0.5 * stop) else 1.0
            step = min(self._adaptive_step(p_prev, stop, g, step_max, self.g_ratio), (goal - self.squeeze()) / self.m)
            if self._move_full(step) == 0:
                break
            p = self._settled_p()                         # always settled: an early read under-reads (+6: 123 vs 264)
            if self.mode == "fault":
                return False, self.p_1s
            ds = self.squeeze_full() - s_prev
            if ds > 0 and p > p_prev:
                g_new = (p - p_prev) / ds
                self._note_gain(g_new)
                g = g_new if g is None else max(g_new, 0.5 * g)   # gains only grow toward closure: keep the bigger
                self.g_local = g
            p_prev, s_prev = p, self.squeeze_full()
        return self.squeeze() >= goal, p_prev

    def hold(self, target: float, timeout_s: float = 60.0, stopped: Callable[[], bool] = lambda: False) -> str:
        """Squeeze to hold target mbar. Returns settled / timeout / at_cap / cannot_reach / stopped / fault.
        With a map from a closing sweep (close_until, same frequency) it first moves to the mapped squeeze and
        takes the local gain from the map; a target above the mapped maximum is cannot_reach at once. Without a
        map it learns the gain from its own moves (only from moves big enough to rise above the noise)."""
        pc = self.pc
        if target > self.p_max - 5.0:
            raise ValueError(f"target {target:g} mbar is above the limit {self.p_max - 5:g} mbar")
        tol = max(float(pc["hold_tol_mbar"]), float(pc["hold_tol_frac"]) * abs(float(target)))
        dt = float(pc["hold_dt"])
        gmin, smax = float(pc["gain_min"]), float(pc["max_step"])
        self.target = float(target)
        if self.pmap and self.touch is not None:
            p_top = max(pp for _, pp in self.pmap)
            if target > p_top + tol:
                self._event("hold_cannot_reach", f"{target:g} mbar is above the mapped maximum {p_top:.1f} mbar")
                return "cannot_reach"
            s_goal, _ = self._map_lookup(target)
            if s_goal is not None:
                # guarded: after opening and re-squeezing, the tube gives more pressure at the same squeeze
                # (relaxation/hysteresis), so the mapped squeeze can overshoot on the steep part (23 Nov sim)
                cap = min(target + 15.0, self.p_max - 15.0) + float(pc["guard_stop_margin_mbar"])
                self.set_squeeze_guarded(s_goal, cap, stopped)
                if self.mode == "fault":
                    return "fault"
        self.mode = "hold"
        t_end = clock() + timeout_s
        in_tol_since = None
        last: Optional[Tuple[float, float]] = None
        self._p_mean(2 * dt)                              # let the last move settle
        while clock() < t_end:
            if stopped():
                return "stopped"
            if self.mode == "fault":
                return "fault"
            p = self._p_mean(dt)
            if p != p:
                continue
            s_now = self.squeeze_full()
            e = target - p
            if abs(e) <= tol:
                in_tol_since = in_tol_since or clock()
                if clock() - in_tol_since >= float(pc["hold_settle_s"]):
                    return "settled"
                continue
            in_tol_since = None
            g = self._map_gain(self.past_touch_full()) if (self.pmap and self.touch is not None) else None
            if g is None:
                if last is not None and abs(s_now - last[0]) >= 1.0 and abs(p - last[1]) > 3 * tol:
                    self.gain = 0.7 * self.gain + 0.3 * abs((p - last[1]) / (s_now - last[0]))
                g = self.gain
            step = max(-smax, min(smax, 0.6 * e / max(g, gmin)))
            if abs(step) < 1.0 / self.m:
                step = math.copysign(1.0 / self.m, e)
            if step > 0:                                  # never predict past p_max - 15 mbar
                room = (self.p_max - 15.0) - p
                if room <= 0 or g * (1.0 / self.m) > room:
                    self._event("hold_at_limit", f"{target:g} mbar: {p:.1f} mbar, one count would pass the limit")
                    return "at_limit"
                step = min(step, room / max(g, gmin))
            last = (s_now, p)
            moved = self._move_full(step)
            if moved == 0 and e > 0:
                self._event("hold_at_cap", f"{target:g} mbar: {p:.1f} mbar at the squeeze cap")
                return "at_cap"
            self.mode = "hold"
        return "timeout"

    # ---- keep the tube closed while the closed point is measured (7 Dec 2026, pq_fine run) ----
    # The silicone tube relaxes after the closing sweep: at 700 and 1000 Hz the flow came back to 12 % and 27 % of Q0
    # during the 8 s closed measurement, and the mean pressure fell (104 -> 88, 67 -> 42 mbar). With
    # closed_hold_reclose on, a background loop re-squeezes reclose_step_full (default the fine closure step, else
    # 1/8) whenever the flow rises above close_flow_frac x Q0, within the squeeze cap. Each re-squeeze is logged.
    def hold_closed_start(self):
        if not bool(self.pc.get("closed_hold_reclose", False)) or self.read_flow is None or self._q0_valid() is None:
            return
        self._reclose_stop = threading.Event()
        self._reclose_n = 0
        step = float(self.pc.get("reclose_step_full") or self.pc.get("close_fine_step_full") or 0.125)

        def loop():
            q0 = self._q0_valid()
            thr = float(self.pc["close_flow_frac"]) * q0
            while not self._reclose_stop.wait(0.5):
                if self.mode == "fault" or q0 is None:
                    return
                q = self._q_mean(0.4)
                if q is None or q <= thr:
                    continue
                before = self.squeeze()
                self._move_full(step)
                if self.squeeze() == before:
                    self._event("reclose_at_cap", f"flow {q:.1f} uL/min = {100 * q / q0:.1f} % of Q0, at the cap")
                    return
                self._reclose_n += 1
                self._event("reclose", f"flow {q:.1f} uL/min = {100 * q / q0:.1f} % of Q0 at {self.p_1s:.1f} mbar: "
                                       f"+{step:g} step -> {self.past_touch_full():.3f} past touch")

        self._reclose_thread = threading.Thread(target=loop, name="pinch-reclose", daemon=True)
        self._reclose_thread.start()

    def hold_closed_stop(self) -> int:
        ev_ = getattr(self, "_reclose_stop", None)
        if ev_ is None:
            return 0
        ev_.set()
        t = getattr(self, "_reclose_thread", None)
        if t is not None:
            t.join(timeout=5.0)
        self._reclose_stop = None
        return int(getattr(self, "_reclose_n", 0))

    # ---- continuous closing sweep (NM 8 Dec 2026: "we are not doing step pressure control, we said we are live
    #      monitoring and then pushing") ----
    def push_until(self, stop_mbar: float, stopped: Callable[[], bool] = lambda: False) -> Tuple[float, str]:
        """Continuous closing sweep. A normal (clamped) move to push_lead_steps before touch, then the plunger runs at
        push_sps counts/s (firmware V<sps>, re-sent every push_refresh_s; syringe_v2 stops by itself 2 s after the last
        command) while pressure and flow are read every push_dt_s and logged (pmap/qmap; pinch/pressure.csv mode
        'closing'). Stops (S) at the first of: flow <= close_flow_frac x Q0 on push_close_n reads in a row
        (closed_by_flow), pressure at the guard below stop_mbar (stop), the squeeze cap (at_cap), no position change
        for push_stall_s (suspected_stall), a fault, Stop, or the timeout. The motor lock is held during the push (no
        other move can interleave); a fault ends the push within one tick, then the fault retract runs. Falls back to
        close_until when the syringe has no velocity mode or touch is unknown. Returns (pressure, reason)."""
        pc = self.pc
        if (not callable(getattr(self.syr, "set_velocity", None)) or not callable(getattr(self.syr, "stop", None))
                or self.touch is None):
            self._event("push_fallback", "no velocity mode or touch unknown: step sweep instead")
            return self.close_until(stop_mbar, stopped=stopped)
        sps = min(300.0, max(1.0, float(pc.get("push_sps") or 16)))
        dt = max(0.02, float(pc.get("push_dt_s") or 0.05))
        refresh = min(1.0, max(0.1, float(pc.get("push_refresh_s") or 0.5)))
        n_need = max(1, int(pc.get("push_close_n") or 3))
        stall_s = max(0.5, float(pc.get("push_stall_s") or 1.5))
        lead = float(pc.get("push_lead_steps") or 0.0)
        stop_mbar = min(stop_mbar, self.p_max - 5.0)
        guard = stop_mbar - float(pc["guard_stop_margin_mbar"])
        cap = self.touch + int(pc["max_squeeze_steps"]) * self.m
        start = self.touch - int(round(lead * self.m))
        if self.squeeze() < start:
            self._move_full((start - self.squeeze()) / self.m)
        if self.mode == "fault":
            return self.p_1s, "fault"
        if self.read_flow is not None and (self.past_touch_full() or 0.0) <= 0:
            self._take_q0("start of the push")
        q0 = self._q0_valid()
        cfrac = float(pc["close_flow_frac"])
        self.mode = "closing"
        self.pmap = []
        self.qmap: List[Tuple[float, float, float]] = []
        reason, n_low, p, q = "stopped", 0, self.p, None
        timeout = max(0, cap - self.squeeze()) / sps * 1.5 + 10.0
        self._event("push_start", f"{sps:g} counts/s from {self.past_touch_full():.2f} full steps past touch; cap "
                                  f"+{float(pc['max_squeeze_steps']):g}, guard {guard:.0f} mbar, "
                                  f"Q0 {'?' if q0 is None else '%.1f' % q0}")
        with self.mlock:
            self._open_ok = False
            t0 = clock()
            t_cmd = -1e9
            last_sq, t_moved = self.squeeze(), t0
            try:
                while True:
                    now = clock()
                    if self.mode == "fault":
                        reason = "fault"
                        break
                    if stopped():
                        reason = "stopped"
                        break
                    sq = self.squeeze()
                    if sq >= cap:
                        reason = "at_cap"
                        break
                    if now - t_cmd >= refresh:
                        self.syr.set_velocity(sps)
                        t_cmd = now
                    with self.lock:
                        p, raw = self.p, self.raw
                    q = None
                    if q0 is not None:
                        try:
                            ok, v = self.read_flow()
                            q = float(v) if ok and v is not None and v == v else None
                        except Exception:  # noqa: BLE001
                            q = None
                    pt = (sq - self.touch) / self.m
                    if p == p:
                        self.pmap.append((pt, p))
                        if q is not None:
                            self.qmap.append((pt, p, q))
                    p_now = max(p if p == p else -1e9, (raw - self.offset) if raw == raw else -1e9)
                    if p_now >= guard:
                        reason = "stop"
                        break
                    if q is not None and q <= cfrac * q0:
                        n_low += 1
                        if n_low >= n_need:
                            reason = "closed_by_flow"
                            break
                    else:
                        n_low = 0
                    if sq != last_sq:
                        last_sq, t_moved = sq, now
                    elif now - t_moved > stall_s:
                        reason = "suspected_stall"
                        break
                    if now - t0 > timeout:
                        reason = "timeout"
                        break
                    time.sleep(max(0.0, dt - (clock() - now)))
            finally:
                try:
                    self.syr.stop()
                except Exception as e:  # noqa: BLE001
                    self._event("push_stop_failed", str(e))
        if self.mode == "fault":
            return self.p_1s, "fault"
        time.sleep(0.15)                                   # the last stream line after S
        pt = self.past_touch_full()
        pts = "?" if pt is None else "%.2f" % pt
        if reason == "closed_by_flow":
            self._event("closed_by_flow", f"flow {q:.1f} uL/min = {100 * q / q0:.1f} % of Q0 {q0:.1f} at {p:.1f} mbar, "
                                          f"{pts} full steps past touch (push)")
            if pt is not None:
                self.n_close_last = pt
        elif reason == "suspected_stall":
            self._event("suspected_stall", f"push: no position change for {stall_s:g} s at {pts} past touch")
        self._event("push_end", f"{reason} at {pts} full steps past touch, {p:.1f} mbar, {len(self.pmap)} points")
        self.mode = "position"
        return p, reason

    def close_until(self, stop_mbar: float, step_full: Optional[float] = None,
                    stopped: Callable[[], bool] = lambda: False) -> Tuple[float, str]:
        """Squeeze step by step until stop_mbar, a plateau (fully closed: the blocked-outlet pressure) or the cap;
        records the map (steps past touch, mbar) that hold() uses. A plateau only counts once the pressure has
        risen plateau_min_rise_mbar above where the sweep started (near touch the tube adds little resistance,
        which must not read as 'closed'). Returns (pressure, reason).
        7 Dec 2026: with a flow reader and Q0 (taken here if unknown, when the sweep starts open) it also stops when
        the flow falls to close_flow_frac x Q0 (reason closed_by_flow); the pressure stop, the plateau and the cap
        stay as backstops. The flow per point goes to qmap (steps past touch, mbar, uL/min). Near the tube each
        forward chunk is checked for a stall (_stall_step); a repeated stall ends the sweep (suspected_stall)."""
        pc = self.pc
        # 7 Dec 2026 (r11, rev B head): the tube closes within ONE full step (+7 -> +8: flow 123 -> 0, 6 -> 140 mbar),
        # so 1-step sweeps jump the pressure. Coarse steps (close_step_full, default 1) until the fine zone, then
        # close_fine_step_full (e.g. 1/8). The fine zone starts at close_fine_after_touch_steps past touch, at a rise
        # of close_fine_from_mbar above the sweep's start, or 3 steps before this run's last closure, whichever comes
        # first. Without the keys the sweep behaves as before.
        base_step = float(pc.get("close_step_full", 1.0)) if step_full is None else float(step_full)
        fine_step = float(pc.get("close_fine_step_full") or 0.0)
        fine_rise = float(pc.get("close_fine_from_mbar") or 0.0)
        fine_after = pc.get("close_fine_after_touch_steps")
        fine_after = None if fine_after in (None, "") else float(fine_after)
        n_last = getattr(self, "n_close_last", None)
        if fine_step > 0 and n_last is not None:
            fine_after = (n_last - 3.0) if fine_after is None else min(fine_after, n_last - 3.0)
        stop_mbar = min(stop_mbar, self.p_max - 5.0)
        self.mode = "closing"
        self.pmap = []
        self.qmap: List[Tuple[float, float, float]] = []
        hist: deque = deque(maxlen=int(pc["plateau_n"]) + 1)
        p_first = None
        if self.read_flow is not None and (self.touch is None or (self.past_touch_full() or 0.0) <= 0):
            self._take_q0("start of the closing sweep")
        q0 = self._q0_valid()
        # 7 Dec 2026 (pq_maxp 1300 Hz: Q0 285 at the open point, ~126 at the sweep start): an inflated Q0 makes the
        # open threshold unreachable and the closure threshold loose. Cross-check: if Q0 exceeds 1.5 x the flow measured
        # now (the tube still open, before the touch zone), replace it with the measured flow.
        if q0 is not None and (self.past_touch_full() or -1.0) < float(pc.get("close_fine_after_touch_steps") or 5.0):
            q_now = self._q_mean(max(0.5, float(pc["flow_window_s"])))
            if q_now is not None and q_now > 0.2 * q0 and q0 > 1.5 * q_now:
                self._event("q0_corrected", f"Q0 {q0:.1f} -> {q_now:.1f} uL/min (flow at the sweep start)")
                self.set_q0(q_now, self.q0_hz, "sweep start (correction)")
                q0 = self._q0_valid()
        cfrac, win = float(pc["close_flow_frac"]), float(pc["flow_window_s"])
        last = None        # (p, flow fraction, full steps moved) of the last forward chunk, for the stall check
        rate = None        # (mbar, flow fraction) per full step of the last chunk that changed P or the flow
        while not stopped():
            if self.mode == "fault":
                return self.p_1s, "fault"
            p = self._settled_p()                         # always settled (an early read under-reads near closure)
            if self.mode == "fault":
                return self.p_1s, "fault"
            q = self._q_mean(win) if q0 is not None else None
            fr = None if q is None else q / q0
            if last is not None:
                p, q, fr, rate, verdict = self._stall_step(last, p, q, fr, q0, rate)
                last = None
                if verdict == "stop":
                    self.mode = "position"
                    return p, "suspected_stall"
                if self.mode == "fault":
                    return self.p_1s, "fault"
            p_first = p if p_first is None else p_first
            pt = self.past_touch_full()
            if pt is not None:
                self.pmap.append((pt, p))
                if q is not None:
                    self.qmap.append((pt, p, q))
            hist.append(p)
            if fr is not None and fr <= cfrac:
                self._event("closed_by_flow", f"flow {q:.1f} uL/min = {100 * fr:.1f} % of Q0 {q0:.1f} at {p:.1f} mbar, "
                                              f"{'?' if pt is None else '%.2f' % pt} full steps past touch")
                if pt is not None:
                    self.n_close_last = pt                 # the next sweep's fine zone starts 3 steps before this
                self.mode = "position"
                return p, "closed_by_flow"
            if p >= stop_mbar:
                self.mode = "position"
                return p, "stop"
            if (len(hist) == hist.maxlen and hist[-1] - hist[0] < float(pc["plateau_mbar"])
                    and p - p_first >= float(pc["plateau_min_rise_mbar"])):
                self.mode = "position"
                return p, "plateau"
            g = self.g_local
            if len(self.pmap) >= 2 and self.pmap[-1][0] > self.pmap[-2][0]:
                g_new = (self.pmap[-1][1] - self.pmap[-2][1]) / (self.pmap[-1][0] - self.pmap[-2][0])
                if g_new > 0:
                    self._note_gain(g_new)
                    g = g_new if g is None else max(g_new, 0.5 * g)
                    self.g_local = g
            if g is None and p > 0.5 * stop_mbar:
                g = None                                   # unknown: _adaptive_step gets a quarter step below
            guard = stop_mbar - float(pc["guard_stop_margin_mbar"])
            if p >= guard:
                self.mode = "position"
                return p, "stop"
            step_now = base_step
            in_fine = fine_step > 0 and ((fine_after is not None and pt is not None and pt >= fine_after)
                                         or (fine_rise > 0 and p - p_first >= fine_rise))
            if in_fine:
                step_now = min(step_now, fine_step)
            smax = min(step_now, 0.25) if (g is None and p > 0.5 * guard) else step_now
            moved = self._move_full(self._adaptive_step(p, guard, g, smax, self.g_ratio))
            if moved == 0:
                self.mode = "position"
                return p, "at_cap"
            last = (p, fr, moved / self.m)
        return self.p_1s, "stopped"

    def _stall_step(self, last, p: float, q: Optional[float], fr: Optional[float], q0: Optional[float], rate):
        """After a forward chunk of close_until. Near the tube (past touch, flow known and the tube not nearly closed):
        when the last chunk that changed something predicts at least stall_min_pred_mbar for this one, and neither the
        pressure rise nor the flow drop reaches stall_frac of its prediction -> suspected_stall: re-read (a slow
        response is not a stall); retry the same chunk once at stall_retry_sps; if that moves P or Q, the first chunk's
        counts were lost (datum shift) and the sweep goes on; if not, the sweep stops (both chunks taken as lost).
        Returns (p, q, flow fraction, rate, 'ok' | 'stop')."""
        pc = self.pc
        p_b, fr_b, ds = last
        win = float(pc["flow_window_s"])

        def changes(p_now, fr_now):
            return p_now - p_b, (None if fr_now is None or fr_b is None else fr_b - fr_now)

        dp, df = changes(p, fr)
        applicable = (bool(pc.get("stall_check", True)) and q0 is not None and ds > 0 and rate is not None
                      and self.touch is not None and (self.past_touch_full() or 0.0) >= 0
                      and fr is not None and fr > 2.0 * float(pc["close_flow_frac"]))
        if applicable:
            pred_p, pred_f = rate[0] * ds, rate[1] * ds
            k = float(pc["stall_frac"])

            def moved_ok(dp_, df_):
                return dp_ >= k * pred_p or (df_ is not None and pred_f >= 0.02 and df_ >= k * pred_f)

            if pred_p >= float(pc["stall_min_pred_mbar"]) and not moved_ok(dp, df):
                lost = int(round(ds * self.m))
                self._event("suspected_stall", f"{ds:.2f} full steps at {self.past_touch_full():.2f} past touch: P "
                                               f"{dp:+.1f} mbar, flow {'?' if df is None else '%+.1f' % (-100 * df)} % "
                                               f"of Q0; expected {pred_p:+.1f} mbar, {-100 * pred_f:+.1f} %")
                p = self._settled_p()                   # 1) a slow response is not a stall
                q = self._q_mean(win)
                fr = None if q is None else q / q0
                dp, df = changes(p, fr)
                if moved_ok(dp, df):
                    self._event("stall_cleared", f"re-read: P {dp:+.1f} mbar")
                else:                                   # 2) the same chunk once more, slower
                    moved = self._move_full(ds, sps=float(pc["stall_retry_sps"]))
                    p = self._settled_p()
                    q = self._q_mean(win)
                    fr = None if q is None else q / q0
                    dp, df = changes(p, fr)
                    if moved > 0 and moved_ok(dp, df):
                        self._lost(lost, "stall: the chunk did not move the plunger, the slower retry did")
                        self._event("stall_retry_ok", f"retry at {pc['stall_retry_sps']} counts/s: P {dp:+.1f} mbar")
                        return p, q, fr, rate, "ok"
                    self._lost(lost + max(0, moved), "stall repeated: no P or flow change after the slower retry")
                    self._event("stall_stop", f"closing sweep stopped at {p:.1f} mbar, squeeze "
                                              f"{self.squeeze_full():.2f} full steps")
                    return p, q, fr, rate, "stop"
        if ds > 0 and (dp >= float(pc["settle_tol_mbar"]) or (df is not None and df >= 0.02)):
            rate = (max(0.0, dp) / ds, max(0.0, df or 0.0) / ds)
        return p, q, fr, rate, "ok"


class PinchPlant:
    """Simulated loop: pump -> sensors -> squeezed flex tube -> reservoir (for tests; no hardware).
    Pump: Q0(f) (1 - P/Pmax(f)), never negative. Tube: gap h = h0 - k (x - x_touch) for x past touch;
    resistance R = R_line + R_tube (h0/h)^3, closed (h <= 0) = tiny leak. The pressure follows the operating
    point with a lag tau_s; the tube relaxes (creep_frac of the squeeze, creep_tau_s). Usable with
    pressure_control.DummySyringe (step(), pos, read_sensor(), range, pressure(), pump_flow_ul_min())."""

    def __init__(self, get_freq: Callable[[], float] = lambda: 0.0, x_touch: int = 600, k_mm_per_count: float = 0.0014,
                 h0_mm: float = 1.59, r_line: float = 0.05, r_tube: float = 0.02, q0: float = 200.0, pmax: float = 250.0,
                 tau_s: float = 0.6, creep_frac: float = 0.05, creep_tau_s: float = 20.0, noise_mbar: float = 0.3,
                 sensor_range=(-344.74, 344.74), seed: int = 3, pos_max: int = 2470 * 16):
        self.get_freq = get_freq
        self.x_touch, self.k, self.h0 = x_touch, k_mm_per_count, h0_mm
        self.r_line, self.r_tube, self.q0, self.pmax = r_line, r_tube, q0, pmax   # R in mbar per (uL/min)
        self.tau, self.cf, self.ct, self.noise = tau_s, creep_frac, creep_tau_s, noise_mbar
        self.range = tuple(sensor_range)
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.x = 0                         # squeeze (motor counts) relative to the start
        self.x_max = 0                     # deepest squeeze reached (tests)
        self.x_relax = 0.0                 # part of the squeeze the tube has relaxed back
        self.pos = pos_max // 2
        self.P = 0.0
        self.t = clock()

    def step(self, direction: int, n: int) -> int:
        with self.lock:
            self._advance()
            self.x += direction * n
            self.x_max = max(self.x_max, self.x)
            self.pos -= direction * n
        return n

    def _gap(self) -> float:
        past = (self.x - self.x_relax) - self.x_touch
        return self.h0 - self.k * past if past > 0 else self.h0

    def _p_target(self) -> float:
        f = float(self.get_freq() or 0.0)
        if f <= 0:
            return 0.0
        h = self._gap()
        r = self.r_line + (self.r_tube * (self.h0 / h) ** 3 if h > 0.01 else 1e6)
        # operating point: P = Q R, Q = q0 (1 - P/pmax)  ->  P = q0 R / (1 + q0 R / pmax)
        return self.q0 * r / (1.0 + self.q0 * r / self.pmax)

    def _advance(self):
        now = clock()
        dt, self.t = now - self.t, now
        if dt <= 0:
            return
        self.P += (self._p_target() - self.P) * (1.0 - math.exp(-dt / self.tau))
        past = max(0.0, self.x - self.x_touch)
        self.x_relax += (self.cf * past - self.x_relax) * (1.0 - math.exp(-dt / self.ct))

    def pressure(self) -> float:
        with self.lock:
            self._advance()
            return self.P

    def pump_flow_ul_min(self, p: float) -> float:
        f = float(self.get_freq() or 0.0)
        return max(0.0, self.q0 * (1.0 - p / self.pmax)) if f > 0 else 0.0

    def read_sensor(self) -> Tuple[bool, float]:
        p = self.pressure() + self.rng.gauss(0.0, self.noise)
        return True, max(self.range[0], min(self.range[1], p))
