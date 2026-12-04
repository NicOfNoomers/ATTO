"""Flash the pump driver XIAO SAMD21 with a UF2 over USB (no button press): 1200-baud touch -> UF2 drive appears ->
check it is the XIAO SAMD21 bootloader -> copy the UF2 -> wait for the app port -> ask '?' and print the reply.

usage: python scripts/flash_driver_uf2.py [--port COM3] [--uf2 firmware/pump_driver_duty_samd21/build/pump_driver_duty_samd21.uf2]

Close the dashboard / any run first (the port must be free). Undo: same script with
--uf2 firmware/driver_backup/CURRENT_20261129_driver_SN688F1175.UF2 (the original firmware, full image).
If the touch does not open a drive (firmware frozen), double-tap the XIAO's reset pads and rerun with --no-touch.
Windows only (drive letters).
"""
import argparse
import ctypes
import os
import shutil
import string
import sys
import time

import serial
import serial.tools.list_ports as lp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_UF2 = os.path.join(ROOT, "firmware", "pump_driver_duty_samd21", "build", "pump_driver_duty_samd21.uf2")


def drives():
    b = ctypes.windll.kernel32.GetLogicalDrives()
    return {c for i, c in enumerate(string.ascii_uppercase) if b >> i & 1}


def xiao_ports():
    return [(p.device, p.serial_number or "") for p in lp.comports() if p.vid == 0x2886 and p.pid == 0x802F]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=None, help="driver COM port (default: the only XIAO SAMD21 app port)")
    ap.add_argument("--uf2", default=DEFAULT_UF2)
    ap.add_argument("--no-touch", action="store_true", help="the UF2 drive is already open (double-tap reset)")
    a = ap.parse_args()
    if not os.path.isfile(a.uf2):
        sys.exit(f"UF2 not found: {a.uf2}")
    before = drives()
    sn = ""
    if not a.no_touch:
        ports = xiao_ports()
        port = a.port or (ports[0][0] if len(ports) == 1 else None)
        if not port:
            sys.exit(f"give --port; XIAO SAMD21 ports found: {ports}")
        sn = dict(ports).get(port, "")
        print(f"1200-baud touch on {port} (SN {sn[:8]})", flush=True)
        s = serial.Serial(port, 1200, write_timeout=0.5)
        time.sleep(0.3)
        s.close()
    new = set()
    for _ in range(40):
        time.sleep(0.5)
        new = drives() - before if not a.no_touch else {d for d in drives() if os.path.isfile(f"{d}:/INFO_UF2.TXT")}
        if new:
            break
    if not new:
        sys.exit("no UF2 drive appeared: double-tap the XIAO's reset pads, then rerun with --no-touch")
    d = sorted(new)[0]
    info = open(f"{d}:/INFO_UF2.TXT").read()
    if "SAMD21G18A-XIAO" not in info:
        sys.exit(f"unexpected bootloader on {d}: (not a XIAO SAMD21), nothing copied:\n{info}")
    print(f"bootloader drive {d}: OK; copying {os.path.basename(a.uf2)}", flush=True)
    shutil.copy(a.uf2, f"{d}:/")
    port = None
    for _ in range(60):
        time.sleep(0.5)
        ports = xiao_ports()
        cand = [p for p, s_ in ports if not sn or s_ == sn]
        if cand:
            port = cand[0]
            break
    if not port:
        sys.exit("app port did not come back within 30 s: check the USB connection")
    time.sleep(1.5)
    s = serial.Serial(port, 115200, timeout=0.5, write_timeout=1.0)
    time.sleep(0.5)
    s.write(b"?\n")
    time.sleep(0.4)
    reply = s.read(300).decode("ascii", "replace").strip()
    s.close()
    print(f"flashed; app port {port}; reply: {reply}")
    if "PUMP_DRIVER_DUTY" not in reply:
        sys.exit("no PUMP_DRIVER_DUTY reply after flashing")


if __name__ == "__main__":
    main()
