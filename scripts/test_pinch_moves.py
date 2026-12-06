"""Regression tests for the 7 Dec pinch fixes: concurrent gotos never pass the back limit; the chunked approach stops
at the first pressure rise. usage: python scripts/test_pinch_moves.py <ATTO repo root>   (expect ALL PASS)"""
import sys
import threading
import time

sys.path.insert(0, sys.argv[1])
import pinch_control as pc  # noqa: E402

M = 16


class Syr:
    """Fake syringe_v2 motor: position counts DOWN as the plunger goes in; each move takes real time."""
    protocol = "v2"

    def __init__(self, pos=-9, touch_full=80, counts_per_s=80 * M):
        self.pos, self.lock = pos, threading.Lock()
        self.start = pos
        self.touch_counts = touch_full * M
        self.cps = counts_per_s

    def position(self):
        with self.lock:
            return self.pos

    def move(self, n, timeout_s=10.0):
        time.sleep(abs(n) / self.cps)              # the chunk takes time, like the real motor
        with self.lock:
            self.pos -= n
        return True

    def pressure(self):
        squeeze = self.start - self.position()
        return 0.5 if squeeze < self.touch_counts else min(108.0, 0.5 + 0.8 * (squeeze - self.touch_counts))


def make(touch_full=80, approach=1650):
    syr = Syr(touch_full=touch_full)
    cfg = {"limit_mbar": 330, "min_mbar": -60,
           "pinch": {"max_squeeze_steps": 40, "approach_steps": approach, "back_limit_pos": -9, "touch_step": 4,
                     "max_search_steps": 100000, "max_move_counts": 800, "touch_settle_s": 0.01}}
    c = pc.PinchController(cfg, syr, lambda: (True, syr.pressure()), microsteps=M)
    c.start_pos = syr.position()
    c.back_limit = c.start_pos - (-9)
    c._p_mean = lambda s: syr.pressure()           # no sampler thread in the test
    return c, syr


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
print(f"5) stopped approach: returns {t}; events {[e['event'] for e in c.events]}")
assert t is None and any(e["event"] == "search_stopped" for e in c.events)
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
ev = [e["event"] for e in c.events]
print(f"6) transient at 128, real touch at 300: touch {t}; events {ev}")
assert t is not None and 292 <= t <= 308 and "approach_transient" in ev
print("ALL PASS")
