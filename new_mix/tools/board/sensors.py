"""Read-only Linux hints and optional telemetry. Board power must be identified by the operator."""
import math
import os
import platform
from pathlib import Path
import threading
import time


def read(path):
    if path is not None:
        try:
            return Path(path).read_text(encoding="utf8", errors="replace").strip().strip("\0")
        except OSError:
            pass
    return None


def value(path, divisor):
    try:
        v = float(read(path)) / divisor
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def inspect_host():
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cpus = []
    for i in allowed or []:
        p = Path(f"/sys/devices/system/cpu/cpu{i}")
        cpus.append(dict(id=i, capacity=read(p/"cpu_capacity"),
                         max_khz=read(p/"cpufreq/cpuinfo_max_freq"),
                         governor=read(p/"cpufreq/scaling_governor"),
                         current_khz=read(p/"cpufreq/scaling_cur_freq")))
    temps = {str(p/"temp"): read(p/"type")
             for p in sorted(Path("/sys/class/thermal").glob("thermal_zone*"))}
    powers = {str(p): dict(name=read(p.parent/"name"),
                           label=read(p.with_name(p.name.replace("_input", "_label"))))
              for p in sorted(Path("/sys/class/hwmon").glob("hwmon*/power*_input"))}
    return dict(board=read("/proc/device-tree/model"), platform=platform.platform(),
                machine=platform.machine(), python=platform.python_version(),
                logical_cpus=os.cpu_count(), allowed=allowed, cpus=cpus,
                available_temp_mc=temps, available_power_uw=powers)


class Meter:
    def __init__(self, args):
        self.paths = dict(temp_c=args.temp_mc, freq_mhz=args.freq_khz, watts=args.power_uw)
        self.rows = []
        self.shutdown = threading.Event()

    def sample(self):
        row = dict(t_s=round(time.perf_counter() - self.start, 6), epoch_ns=time.time_ns())
        for name, path in self.paths.items():
            v = value(path, 1e6 if name == "watts" else 1e3)
            if v is not None and ((name == "watts" and v < 0) or
                                  (name == "freq_mhz" and v <= 0) or
                                  (name == "temp_c" and not -50 <= v <= 180)):
                v = None
            row[name] = v
        self.rows.append(row)

    def loop(self):
        while not self.shutdown.wait(0.5):
            self.sample()

    def begin(self):
        self.start = time.perf_counter()
        self.sample()
        self.thread = threading.Thread(target=self.loop, name="sensor", daemon=True)
        self.thread.start()

    def finish(self):
        self.shutdown.set()
        self.thread.join()
        self.sample()

    def stats(self, completed, ontime):
        out = {}
        dt = [b["t_s"] - a["t_s"] for a, b in zip(self.rows, self.rows[1:])]
        for name in self.paths:
            data = [r[name] for r in self.rows]
            values = [x for x in data if x is not None]
            good = len(values) == len(data) and dt and max(dt) < 1.6 and sum(dt) > 0
            integral = (sum((a+b)*t*0.5 for a, b, t in zip(data, data[1:], dt))
                        if good else None)
            out[name] = dict(samples=len(values), total_samples=len(data),
                             min=min(values, default=None), max=max(values, default=None),
                             mean=integral/sum(dt) if good else None)
            if name == "watts":
                out.update(board_j=integral,
                           j_per_completed=integral/completed if good and completed else None,
                           j_per_ontime=integral/ontime if good and ontime else None)
        return out


def stable(rows, window=30):
    """A limited temperature screen only. No claim of thermal equilibrium."""
    if not rows or rows[-1]["t_s"] - rows[0]["t_s"] < window:
        return None
    tail = [r for r in rows if r["t_s"] >= rows[-1]["t_s"]-window]
    if len(tail) < window or any(r["temp_c"] is None for r in tail):
        return None
    if any(b["t_s"] - a["t_s"] > 1.6 for a,b in zip(tail,tail[1:])):
        return None
    xs = [r["temp_c"] for r in tail]
    a,b = xs[:len(xs)//2], xs[len(xs)//2:]
    return max(xs)-min(xs) <= 2 and abs(sum(a)/len(a)-sum(b)/len(b)) <= 1
