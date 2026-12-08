"""Regression tests for the 7 Dec pinch fixes: concurrent gotos never pass the back limit; the chunked approach stops
at the first pressure rise; feedback moves (flow and pressure, not counts), the speed cap, HOLD, stall detection.
usage: python scripts/test_pinch_moves.py <ATTO repo root>   (expect ALL PASS)"""
import random
import sys
import threading
import time

sys.path.insert(0, sys.argv[1])
import pinch_control as pc  # noqa: E402

M = 16
Q0 = 120.0                                        # open-tube flow of the simulated loop (uL/min)


class Syr:
    """Fake syringe_v2 motor on a flex tube. Position counts DOWN as the plunger goes in; each move takes real time.
    The PHYSICAL plunger can lag its count (lost steps): physical squeeze = counted squeeze - lost. Pressure and flow
    follow the PHYSICAL squeeze: 0.8 mbar per count past touch up to 108 mbar (dead-head), flow Q0 (1 - P/Pmax), i.e.
    from 120 uL/min to 0 over ~8.4 full steps past touch."""
    protocol = "v2"

    def __init__(self, pos=-9, touch_full=80, counts_per_s=80 * M):
        self.pos, self.lock = pos, threading.Lock()
        self.start = pos
        self.touch_counts = touch_full * M
        self.cps = counts_per_s
        self.lost = 0                  # counts reported but not moved (+ = the plunger is behind its count)
        self.move_sps = 1500           # what pressure_control.make_syringe sets for the syringe
        self.sps_log = []              # (move_sps, counted squeeze before, counts) per move
        self.hold = None
        self.fast_loss = 0.0           # fraction of every chunk lost when commanded faster than 450 counts/s
        self.rand_loss = 0.0           # probability that a forward chunk under load loses 30-70 % of its counts
        self.rng = random.Random(7)
        self.lose_at_full = None       # the first forward chunk starting >= touch + this loses all its counts (once)
        self.wall_full = None          # the plunger cannot go past touch + this (persistent stall)
        self.flow_stuck = False        # the tube does not reopen

    def open(self):
        pass

    def close(self):
        pass

    def set_hold(self, on):
        self.hold = bool(on)

    def position(self):
        with self.lock:
            return self.pos

    def phys(self):
        with self.lock:
            return self.start - self.pos - self.lost

    def move(self, n, timeout_s=10.0):
        time.sleep(abs(n) / self.cps)              # the chunk takes time, like the real motor
        with self.lock:
            sq = self.start - self.pos - self.lost
            self.sps_log.append((self.move_sps, self.start - self.pos, n))
            loss = int(round(abs(n) * self.fast_loss)) if self.move_sps > 450 else 0
            if n > 0 and sq + n > self.touch_counts:                    # pushing the tube: under load
                if self.lose_at_full is not None and sq >= self.touch_counts + self.lose_at_full * M:
                    loss, self.lose_at_full = n, None
                elif self.wall_full is not None:
                    loss = max(loss, sq + n - (self.touch_counts + self.wall_full * M))
                if self.rand_loss and self.rng.random() < self.rand_loss:
                    loss = max(loss, int(n * self.rng.uniform(0.3, 0.7)))
            loss = max(0, min(abs(n), loss))
            self.pos -= n
            self.lost += loss if n > 0 else -loss
        return True

    def pressure(self):
        past = self.phys() - self.touch_counts
        return 0.5 if past < 0 else min(108.0, 0.5 + 0.8 * past)

    def flow(self):
        return 0.0 if self.flow_stuck else Q0 * max(0.0, 1.0 - (self.pressure() - 0.5) / 107.5)


def make(touch_full=80, approach=1650, flow=False, **extra):
    syr = Syr(touch_full=touch_full)
    cfg = {"limit_mbar": 330, "min_mbar": -60,
           "pinch": {"max_squeeze_steps": 40, "approach_steps": approach, "back_limit_pos": -9, "touch_step": 4,
                     "max_search_steps": 100000, "max_move_counts": 800, "touch_settle_s": 0.01,
                     "flow_window_s": 0.0, "q0_measure_s": 0.0, **extra}}
    c = pc.PinchController(cfg, syr, lambda: (True, syr.pressure()), microsteps=M,
                           read_flow=(lambda: (True, syr.flow())) if flow else None)
    c.start_pos = syr.position()
    c.back_limit = c.start_pos - (-9)
    c._p_mean = lambda s: syr.pressure()           # no sampler thread in the test
    return c, syr


def ev(c):
    return [e["event"] for e in c.events]


def closed_state(c, syr, touch_full):
    """From a fresh controller: touch known, Q0 known, plunger open."""
    c.touch = touch_full * M
    c.set_q0(syr.flow(), src="test")
    return c


# 1) r6 scenario: plunger at 1673 counted steps, two threads both goto(0) (find_touch return + teardown go_open)
c, syr = make()
syr.pos = c.start_pos - 1673 * M
t1 = threading.Thread(target=lambda: c._goto_squeeze(0))
t1.start()
time.sleep(0.3)                                   # the second goto starts while the first is still moving
c._goto_squeeze(0)
t1.join()
print(f"1) concurrent gotos: final squeeze {c.squeeze_full():.1f} full steps (must be 0.0, r6 bug gave -1334)")
assert abs(c.squeeze_full()) < 1e-9

# 2) a backward request larger than the room behind is clamped on the live position
c, syr = make()
syr.pos = c.start_pos - 100 * M
c._move_full(-5000)
print(f"2) -5000 from 100: final squeeze {c.squeeze_full():.1f} (must be 0.0)")
assert abs(c.squeeze_full()) < 1e-9

# 3) chunked approach finds the touch at ~80 instead of driving to 1650
c, syr = make(touch_full=80)
t = c.find_touch(lambda: False)
print(f"3) approach: touch {t} full steps, plunger at {c.squeeze_full():.1f} (touch at 80; must stop near it, not 1650)")
assert t is not None and 72 <= t <= 88 and c.squeeze_full() <= 96

# 4) cap past touch still holds for a forward move
c._move_full(500)
print(f"4) +500 after touch {c.touch / M:.0f}: squeeze {c.squeeze_full():.1f} (cap = touch + 40)")
assert c.squeeze_full() <= c.touch / M + 40 + 1e-9

# 5) stop during the approach returns None and logs search_stopped
c, syr = make(touch_full=5000)
stop_at = time.time() + 0.5
t = c.find_touch(lambda: time.time() > stop_at)
print(f"5) stopped approach: returns {t}; events {ev(c)}")
assert t is None and "search_stopped" in ev(c)
# 6) r7: a single transient during the approach is NOT a touch (confirmation re-read)
c, syr = make(touch_full=300)
spike = {"at": 128 * M, "done": False}
real = syr.pressure


def p_with_spike():
    sq = syr.start - syr.position()
    if not spike["done"] and sq >= spike["at"]:
        spike["done"] = True
        return 7.8                                # one reading only, like the r7 blip
    return real()


c._p_mean = lambda s: p_with_spike()
t = c.find_touch(lambda: False)
print(f"6) transient at 128, real touch at 300: touch {t}; events {ev(c)}")
assert t is not None and 292 <= t <= 308 and "approach_transient" in ev(c)

# 7) speed cap and HOLD: open() sets 450 (not make_syringe's 1500) and HOLD 1; every pinch move <= 450, after the
#    touch (all moves near the tube) <= 300; close() releases the hold
c, syr = make(touch_full=80, flow=True)
c.open()
sps_open, hold_open = syr.move_sps, syr.hold
t = c.find_touch(lambda: False)
n_approach = len(syr.sps_log)
c.go_open()
p7, why7 = c.close_until(300)
c.go_open()
all_sps = sorted({s for s, _, _ in syr.sps_log})
after = sorted({s for s, _, _ in syr.sps_log[n_approach:]})
c.close()
print(f"7) speed: at open {sps_open} counts/s, HOLD {hold_open}; speeds used {all_sps}, after touch {after}; "
      f"HOLD after close {syr.hold}")
assert sps_open == 450 and hold_open is True and syr.hold is False
assert max(all_sps) <= 450 and max(after) <= 300 and syr.lost == 0

# 8) close by flow: the sweep stops when the flow falls to 5 % of Q0 (pressure stop 300 is above the dead-head 108)
c, syr = make(touch_full=80, flow=True)
closed_state(c, syr, 80)
syr.pos = c.start_pos - 60 * M                    # open, 20 steps before the tube
p, why = c.close_until(300)
q8 = syr.flow()
print(f"8) close by flow: {why} at {p:.1f} mbar, flow {q8:.1f} uL/min ({100 * q8 / Q0:.1f} % of Q0), "
      f"{c.past_touch_full():.2f} steps past touch; events {[e for e in ev(c) if 'flow' in e or e == 'q0']}")
assert why == "closed_by_flow" and q8 <= 0.05 * Q0 + 1e-9 and "closed_by_flow" in ev(c)
assert c.past_touch_full() < 40 and len(c.qmap) == len(c.pmap)

# 9) open by flow: retract until the flow is >= 90 % of Q0 (confirmed), then 20 full steps more
c.go_open()
q9 = syr.flow()
print(f"9) open by flow: flow {q9:.1f} uL/min ({100 * q9 / Q0:.0f} %), squeeze {c.squeeze_full():.1f} "
      f"(touch {c.touch / M:.0f}, margin 20); {[e['detail'] for e in c.events if e['event'] == 'open_by_flow']}")
assert q9 >= 0.9 * Q0 and 80 - 20 - 5 - 1 <= c.squeeze_full() <= 80 - 20 + 1e-9 and "open_by_flow" in ev(c)
n_moves = len(syr.sps_log)
c.go_open()                                       # opened by flow, nothing forward since: no move
assert len(syr.sps_log) == n_moves

# 10) open by flow near the back limit: the margin is clamped there, never behind it
c, syr = make(touch_full=10, flow=True)
closed_state(c, syr, 10)
syr.pos = c.start_pos - 19 * M                    # closed (9 steps past touch)
c.go_open()
print(f"10) open by flow, touch 10 steps from the back limit: squeeze {c.squeeze_full():.1f} (floor 0), flow "
      f"{syr.flow():.0f}, lowest {c.min_squeeze_seen / M:.1f}")
assert abs(c.squeeze_full()) < 1e-9 and c.min_squeeze_seen >= 0 and syr.flow() >= 0.9 * Q0

# 11) the flow never comes back: retract to the back limit, log open_not_reached, stop there
c, syr = make(touch_full=80, flow=True)
closed_state(c, syr, 80)
syr.pos = c.start_pos - 88 * M
syr.flow_stuck = True
c.go_open()
print(f"11) flow stuck at 0: squeeze {c.squeeze_full():.1f} (floor 0); events {ev(c)}")
assert abs(c.squeeze_full()) < 1e-9 and "open_not_reached" in ev(c) and c.min_squeeze_seen >= 0

# 12) return by flow after a stopped search (the plunger pressing the tube): not goto(0), retract until the flow is
#     back + margin. touch_mbar 1000: the pressure never "rises" enough; Stop once the plunger is 15 steps in.
c, syr = make(touch_full=60, approach=0, flow=True, touch_mbar=1000.0)
latch = {"on": False}


def stop12():
    latch["on"] = latch["on"] or syr.phys() >= 75 * M
    return latch["on"]


t = c.find_touch(stop12)
q12 = syr.flow()
print(f"12) return after a stopped search: touch {t}, squeeze {c.squeeze_full():.1f} (tube at 60: expect ~36-40, "
      f"not 0), flow {q12:.0f} uL/min; events {ev(c)}")
assert t is None and "search_stopped" in ev(c) and "open_by_flow" in ev(c)
assert q12 >= 0.9 * Q0 and 30 <= c.squeeze_full() <= 42

# 13) STALL SIM
# a) the fake loses 30 % of every chunk faster than 450 counts/s: the old 1500 drifts, the capped speed does not
drift = {}
for label, sps in (("1500 (old)", 1500), ("capped", None)):
    c, syr = make(touch_full=80, flow=True)
    syr.fast_loss = 0.3
    if sps:
        c.pc["move_sps"] = c.pc["near_tube_sps"] = sps
    c.find_touch(lambda: False)
    c.go_open()
    c.close_until(300)
    drift[label] = syr.lost / M
print(f"13a) count drift after touch + open + close: {drift} full steps")
assert drift["1500 (old)"] > 5 and drift["capped"] == 0

# b) random lost steps under load at 450 (30-70 % of a chunk, p = 0.6): three close/open cycles. The counts drift, the
#    feedback moves still end physically closed (flow <= 5 %) and open (flow >= 90 %)
c, syr = make(touch_full=80, flow=True)
closed_state(c, syr, 80)
syr.pos = c.start_pos - 60 * M
syr.rand_loss = 0.6
states = []
for k in range(3):
    p, why = c.close_until(300)
    qc = syr.flow()
    c.go_open()
    qo = syr.flow()
    states.append((why, round(qc, 1), round(qo, 1), round(syr.lost / M, 2)))
print(f"13b) random losses, 3 cycles (reason, closed flow, open flow, counts ahead of the plunger): {states}")
assert all(w == "closed_by_flow" and qc <= 0.05 * Q0 and qo >= 0.9 * Q0 for w, qc, qo, _ in states)
assert syr.lost >= M and "suspected_stall" not in ev(c)

# c) one chunk lost completely near the tube: suspected_stall, the slower retry moves -> datum shift (counts
#    physical again) and the sweep goes on to closed_by_flow
c, syr = make(touch_full=80, flow=True)
closed_state(c, syr, 80)
syr.pos = c.start_pos - 60 * M
syr.lose_at_full = 3
p, why = c.close_until(300)
print(f"13c) one lost chunk: {why}, flow {syr.flow():.1f}; controller squeeze {c.squeeze()} counts, physical "
      f"{syr.phys()}; events {[e for e in ev(c) if 'stall' in e or 'datum' in e]}; retry speeds "
      f"{sorted({s for s, _, _ in syr.sps_log})}")
assert why == "closed_by_flow" and syr.flow() <= 0.05 * Q0
assert {"suspected_stall", "stall_retry_ok", "datum_shift"} <= set(ev(c)) and c.squeeze() == syr.phys()
assert max(s for s, _, _ in syr.sps_log) <= 300 and 150 in {s for s, _, _ in syr.sps_log}

# d) the plunger cannot go past touch + 4 (persistent stall): suspected_stall, retry fails, the sweep stops
c, syr = make(touch_full=80, flow=True)
closed_state(c, syr, 80)
syr.pos = c.start_pos - 60 * M
syr.wall_full = 4
p, why = c.close_until(300)
print(f"13d) persistent stall: {why} at {p:.1f} mbar, flow {syr.flow():.0f}; controller squeeze {c.squeeze()} counts, "
      f"physical {syr.phys()}; events {[e for e in ev(c) if 'stall' in e or 'datum' in e]}")
assert why == "suspected_stall" and {"suspected_stall", "stall_stop"} <= set(ev(c)) and c.squeeze() == syr.phys()
c.go_open()
assert syr.flow() >= 0.9 * Q0
# 14) r11 (7 Dec): the rev B tube closes within ONE full step (+7 -> +8). Coarse 1-step sweeps catch at most one
#     point in the transition; with close_fine_step_full 1/8 from close_fine_after_touch_steps 5 the map resolves it.
def steep(syr, touch_full=80, a=7.0, b=8.0, pmax=140.0):
    def pressure():
        past = (syr.phys() - touch_full * M) / M
        if past <= a:
            return 0.5
        return min(pmax, 0.5 + (pmax - 0.5) * (past - a) / (b - a))

    def flow():
        return Q0 * max(0.0, 1.0 - (pressure() - 0.5) / (pmax - 0.5))
    return pressure, flow


def sweep14(**keys):
    c, syr = make(touch_full=80, flow=True, **keys)
    pr, fl = steep(syr)
    syr.pressure, syr.flow = pr, fl
    c.read_sensor = lambda: (True, pr())
    c._p_mean = lambda s: pr()
    c.read_flow = lambda: (True, fl())
    closed_state(c, syr, 80)
    syr.pos = c.start_pos - 70 * M                # 10 steps before the tube
    p, why = c.close_until(300)
    mid = [round(pt, 3) for pt, pv in c.pmap if 10.0 < pv < 130.0]
    return c, why, mid


c14a, why_a, mid_a = sweep14()
c14b, why_b, mid_b = sweep14(close_fine_step_full=0.125, close_fine_after_touch_steps=5)
print(f"14) one-step closure: coarse {why_a}, {len(mid_a)} points inside the transition; "
      f"fine 1/8 from +5: {why_b}, {len(mid_b)} points {mid_b}; n_close_last {c14b.n_close_last:.3f}")
assert why_a == "closed_by_flow" and why_b == "closed_by_flow"
assert len(mid_a) <= 1 and len(mid_b) >= 4 and 7.0 < c14b.n_close_last <= 8.0


# 15) pq_fine (7 Dec): the tube relaxes open during the closed point. With closed_hold_reclose the controller
#     re-squeezes in fine steps (within the cap) and the flow stays <= 5 % of Q0; without it the tube drifts open.
def relax15(reclose):
    keys = dict(close_fine_step_full=0.125, close_fine_after_touch_steps=5, max_squeeze_steps=12)
    if reclose:
        keys["closed_hold_reclose"] = True
    c, syr = make(touch_full=80, flow=True, **keys)
    pr, fl = steep(syr)
    syr.pressure, syr.flow = pr, fl
    c.read_sensor = lambda: (True, pr())
    c._p_mean = lambda s: pr()
    c.read_flow = lambda: (True, fl())
    closed_state(c, syr, 80)
    syr.pos = c.start_pos - 70 * M
    p, why = c.close_until(300)
    stop = threading.Event()

    def relax():                                  # the tube pushes the slider back 1 count (1/16 step) per second
        while not stop.wait(1.0):                 # (rig: 12-27 % flow back over 8 s, well under 1/8 step)
            with syr.lock:
                syr.lost += 1
    t = threading.Thread(target=relax, daemon=True)
    t.start()
    c.hold_closed_start()
    qs = []
    t_end = time.time() + 8.0                     # an 8 s closed point, as in the PQ config
    while time.time() < t_end:
        qs.append(fl())
        time.sleep(0.1)
    n = c.hold_closed_stop()
    stop.set()
    t.join()
    return why, sum(qs) / len(qs), n, [e["event"] for e in c.events if e["event"].startswith("reclose")]


w_on, q_on, n_on, e_on = relax15(True)
w_off, q_off, n_off, _ = relax15(False)
print(f"15) relaxing tube, 8 s closed point: reclose on -> mean flow {q_on:.1f} uL/min ({100 * q_on / Q0:.1f} % of Q0), "
      f"{n_on} re-squeezes; off -> mean flow {q_off:.1f} ({100 * q_off / Q0:.1f} %)")
assert w_on == "closed_by_flow" and q_on <= 0.05 * Q0 and n_on >= 1 and "reclose" in e_on
assert q_off > 2 * 0.05 * Q0 and n_off == 0

# 16) pq_maxp (7 Dec): an inflated Q0 (285 vs ~120 at the sweep start) is corrected at the start of the sweep
c, syr = make(touch_full=80, flow=True, close_fine_step_full=0.125, close_fine_after_touch_steps=5)
closed_state(c, syr, 80)
c.set_q0(285.0, src="test inflated")
syr.pos = c.start_pos - 60 * M
p16, why16 = c.close_until(300)
print(f"16) inflated Q0 285: corrected to {c.q0:.1f}; {why16}; events {[e for e in ev(c) if 'q0' in e]}")
assert "q0_corrected" in ev(c) and abs(c.q0 - Q0) < 5 and why16 == "closed_by_flow"


# 17) 8 Dec (NM: "live monitoring and then pushing"): push_until runs the motor at constant velocity (firmware V<sps>,
#     re-sent; the firmware stops 2 s after the last command) and logs P and flow live. On the one-step closure of
#     test 14 it must stop by flow just past closure, with many points inside the transition, and leave the motor stopped.
class VelSyr(Syr):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.v, self.t_cmd, self.n_vcmd, self._run = 0.0, 0.0, 0, True
        threading.Thread(target=self._loop, daemon=True).start()

    deaf = False                                  # True: only the first V command arrives (lost link)

    def set_velocity(self, sps):
        with self.lock:
            self.n_vcmd += 1
            if self.deaf and self.n_vcmd > 1:
                return
            self.v, self.t_cmd = float(sps), time.time()

    def stop(self):
        with self.lock:
            self.v = 0.0

    def _loop(self):
        acc = 0.0
        while self._run:
            time.sleep(0.005)
            with self.lock:
                if self.v and time.time() - self.t_cmd > 2.0:     # syringe_v2 watchdog
                    self.v = 0.0
                acc += self.v * 0.005
                n = int(acc)
                acc -= n
                self.pos -= n                                     # + velocity = push in = count down


def push17(sps, deaf=False):
    syr = VelSyr(touch_full=80)
    syr.deaf = deaf
    cfg = {"limit_mbar": 330, "min_mbar": -60,
           "pinch": {"max_squeeze_steps": 40, "approach_steps": 1650, "back_limit_pos": -9, "touch_step": 4,
                     "max_search_steps": 100000, "max_move_counts": 800, "touch_settle_s": 0.01,
                     "flow_window_s": 0.0, "q0_measure_s": 0.0, "close_mode": "push", "push_sps": sps,
                     "push_lead_steps": 2.0, "push_stall_s": 0.6}}
    c = pc.PinchController(cfg, syr, lambda: (True, 0.0), microsteps=M, read_flow=lambda: (True, 0.0))
    c.start_pos = syr.position()
    c.back_limit = c.start_pos - (-9)
    pr, fl = steep(syr)
    syr.pressure, syr.flow = pr, fl
    c.read_sensor = lambda: (True, pr())
    c._p_mean = lambda s: pr()
    c.read_flow = lambda: (True, fl())
    c.offset = 0.0
    stop_feed = threading.Event()

    def feed():                                   # stands in for the sampler thread: live p/raw
        while not stop_feed.wait(0.01):
            v = pr()
            with c.lock:
                c.p, c.raw = v, v
    threading.Thread(target=feed, daemon=True).start()
    closed_state(c, syr, 80)
    syr.pos = c.start_pos - 70 * M                # open, 10 full steps before the tube
    t = time.time()
    p, why = c.push_until(300)
    dur = time.time() - t
    time.sleep(0.2)
    stop_feed.set()
    syr._run = False
    mid = [round(pt, 3) for pt, pv in c.pmap if 10.0 < pv < 130.0]
    return c, syr, p, why, mid, dur


c17, s17, p17, why17, mid17, dur17 = push17(sps=32)
print(f"17) push at 32 counts/s (2 full steps/s): {why17} at {p17:.1f} mbar, {c17.past_touch_full():.3f} past touch, "
      f"{len(mid17)} points in the transition, {len(c17.pmap)} logged, {s17.n_vcmd} V commands, {dur17:.1f} s; "
      f"motor v={s17.v}; events {[e for e in ev(c17) if 'push' in e or 'closed' in e]}")
assert why17 == "closed_by_flow" and s17.v == 0.0
# transition = 1 full step = 0.5 s at 32 counts/s -> ~10 reads at 50 ms; stop within (3 reads + 2 ticks) x 2 steps/s
assert 7.0 < c17.past_touch_full() <= 8.5 and len(mid17) >= 6 and s17.n_vcmd >= 2
assert c17.past_touch_full() >= -2.01 - 1e-9 and "push_start" in ev(c17) and "push_end" in ev(c17)
# 17b) the V commands stop arriving after the first: the firmware watchdog stops the motor after 2 s, the count
#      stops moving, and push_until ends with suspected_stall (an open-loop slip cannot show in the count; the cap
#      bounds it)
c17b, s17b, p17b, why17b, _, _ = push17(sps=64, deaf=True)
print(f"17b) lost V commands: {why17b} at {c17b.past_touch_full():.2f} past touch; motor v={s17b.v}")
assert why17b == "suspected_stall" and s17b.v == 0.0 and c17b.past_touch_full() < 7.0
print("ALL PASS")
