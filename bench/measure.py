"""Nonprivileged macOS benchmark sampling; byte counts are physical bytes.

System used excludes clean file cache and purgeable pages, so do not add
process footprints or GPU allocations to it. System resident occupied is
also provided (includes reclaimable file cache). Energy is whole-machine
system power estimated from macmon SMC samples, not GPU/process energy.
A change of power source or configured power mode invalidates the energy estimate.
"""

import atexit
import ctypes as C
from datetime import datetime
import json
import math
import os
from functools import cache
from pathlib import Path
import plistlib
from tempfile import TemporaryDirectory
import shutil
import subprocess
import threading
import time

WORKER_LIMIT = 15_000_000_000
HOST_RESERVE = 1_000_000_000


# Only the adaptive worker receives a path from its supervising launcher.
# The launcher and benchmarks always compile their own private copy.
SENSOR_LIBRARY = None


@cache
def sensor_path():
    if SENSOR_LIBRARY:
        return SENSOR_LIBRARY
    tmp = TemporaryDirectory()
    atexit.register(tmp.cleanup)
    library = Path(tmp.name) / "sensor.dylib"
    subprocess.run([
        "/usr/bin/xcrun", "clang", "-O2", "-fobjc-arc", "-dynamiclib",
        "-framework", "IOKit", "-framework", "Foundation",
        Path(__file__).with_name("sensor.m"), "-o", library,
    ], check=True)
    return str(library)


@cache
def _sensor():
    lib = C.CDLL(sensor_path())
    lib.sample_host.argtypes = [C.POINTER(C.c_int64)]
    lib.inference_pids.argtypes = [C.POINTER(C.c_int), C.c_int, C.c_int]
    lib.descends_from.argtypes = [C.c_int, C.c_int]
    return lib


def _servers(session=0):
    """All potential competitors, or only workers in a private launcher session."""
    matches = (C.c_int * 128)()
    n = _sensor().inference_pids(matches, len(matches), session)
    if n < 0:
        raise RuntimeError("Failed to enumerate active model servers")
    return set(matches[:n])


def _competing(pid):
    """Reject active servers and other large jobs outside this trial's process tree."""
    others = _servers() - {pid}
    if not others:
        return False
    # Do not block the 250 ms memory watchdog on a stalled process listing.
    # Without a timely CPU sample neither a benchmark nor a larger cache is safe.
    try:
        ps = subprocess.run(
            ["/bin/ps", "-p", ",".join(map(str, others)), "-o", "ppid=,%cpu="],
            capture_output=True, text=True, timeout=0.15,
        )
    except subprocess.TimeoutExpired:
        return True
    if ps.returncode and others.intersection(_servers()):
        raise RuntimeError("Failed to sample model server CPU")
    for line in ps.stdout.splitlines():
        parent, cpu = line.split()
        if float(cpu) > 2 and not (pid and _sensor().descends_from(int(parent), pid)):
            return True
    return False


_libproc = C.CDLL("/usr/lib/libproc.dylib")
_rusage = _libproc.proc_pid_rusage
_rusage.argtypes = [C.c_int, C.c_int, C.c_void_p]
_rusage.restype = C.c_int
_children = _libproc.proc_listchildpids
_children.argtypes = [C.c_int, C.POINTER(C.c_int), C.c_int]


def _process_memory(pid, reads=None):
    # RUSAGE_INFO_V2, SDK sys/resource.h: UUID followed by eighteen uint64s.
    buf = (C.c_uint64 * 20)()
    if not pid or _rusage(pid, 2, C.byref(buf)):
        return None, None
    if reads is not None:
        reads[f"{pid}:{buf[10]}"] = int(buf[18])  # PID and start time survive PID reuse.
    return int(buf[9]), int(buf[8])


def _footprint(pid):
    return _process_memory(pid)[0]


def _tree_memory(pid, reads=None):
    """Count a Metal worker even when the tracked PID is its HTTP frontend."""
    if not pid:
        return None, None
    footprint = resident = 0
    pending, seen = [pid], set()
    children = (C.c_int * 64)()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        size, rss = _process_memory(current, reads)
        count = _children(current, children, C.sizeof(children))
        if size is None or count < 0:
            # A short-lived worker can exit after its parent was sampled.
            try:
                os.kill(current, 0)
            except ProcessLookupError:
                continue
            raise RuntimeError("Missing live worker memory counters")
        footprint += size
        resident += rss
        if count >= len(children):
            raise RuntimeError("Incomplete worker process tree")
        if count > 0:
            pending.extend(children[:count])
    return footprint or None, resident or None


def disk_reads(samples):
    """Observed process disk reads, not total SSD traffic or file-cache hits."""
    counters = [s["reads"] for s in samples]
    if not counters or any(c is None for c in counters):
        return None
    # Retain the final reading of each exited worker. This still misses
    # processes born and reaped entirely between samples.
    latest = {}
    for row in counters:
        latest.update(row)
    return sum(latest.values()) - sum(counters[0].values()) if latest else None


def internal_reads():
    """Whole-device cross-check. Exclude virtual disks and external volumes."""
    try:
        entries = plistlib.loads(subprocess.check_output(
            ["/usr/sbin/ioreg", "-r", "-c", "IONVMeBlockStorageDevice", "-d2", "-a", "-l"],
            stderr=subprocess.DEVNULL, timeout=2,
        ))
        return {
            child["IORegistryEntryID"]: child["Statistics"]["Bytes (Read)"]
            for drive in entries
            if drive.get("Protocol Characteristics", {}).get("Physical Interconnect Location") == "Internal"
            for child in drive["IORegistryEntryChildren"]
            if child.get("IOClass") == "IOBlockStorageDriver"
        }
    except (OSError, subprocess.SubprocessError, plistlib.InvalidFileException, KeyError, ValueError):
        return {}


def read_delta(before, after):
    if before and before.keys() == after.keys() and all(after[k] >= v for k, v in before.items()):
        return sum(after.values()) - sum(before.values())


def _valid_watts(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _integrate(points, start, stop, interval):
    """Trapezoidal integration of positive, timestamped system power samples."""
    if (
        not math.isfinite(start)
        or not math.isfinite(stop)
        or stop <= start
        or len(points) < 2
        or any(
            not isinstance(t, (int, float)) or not math.isfinite(t) or not _valid_watts(w) for t, w in points
        )
        or points[0][0] > start + 1.5 * interval
        or points[-1][0] < stop - 1.5 * interval
        or any(not 0 < b[0] - a[0] <= 2 * interval for a, b in zip(points, points[1:]))
    ):
        return None

    def watts(t):
        for (a, w1), (b, w2) in zip(points, points[1:]):
            if a <= t <= b:
                return w1 + (w2 - w1) * (t - a) / (b - a)
        return points[0 if t < points[0][0] else -1][1]

    clipped = [(start, watts(start))] + [(t, w) for t, w in points if start < t < stop]
    clipped.append((stop, watts(stop)))
    return sum((b - a) * (w1 + w2) / 2 for (a, w1), (b, w2) in zip(clipped, clipped[1:]))


def _sample(pid, *, competition=True):
    busy = competition and _competing(pid)
    reads = {}
    footprint, resident = _tree_memory(pid, reads)
    data = (C.c_int64 * 13)()
    error = _sensor().sample_host(data)
    if error:
        raise RuntimeError(f"Host counter unavailable: sensor.m status {error}")
    used, occupied, wired, compressed, swap, swapins, writes, pressure, thermal, source, low, percent, gpu = (
        data
    )
    return dict(
        inference_busy=busy,
        t=time.monotonic(),
        system_used_bytes=used,
        system_occupied_bytes=occupied,
        wired_bytes=wired,
        compressed_bytes=compressed,
        swap_used_bytes=swap,
        swapin_bytes=swapins,
        swapout_bytes=writes,
        pressure=pressure,
        thermal=thermal,
        power_source=("unknown", "AC", "battery")[source],
        power_profile={"lowpowermode": low},
        battery_percent=None if percent < 0 else percent,
        gpu_in_use_bytes=gpu,
        process_footprint_bytes=footprint,
        process_resident_bytes=resident,
        reads=reads if not pid or reads else None,
    )


def has_room(sample, physical):
    """Check the entire larger worker, not just its extra memory, before loading."""
    return (sample["pressure"] == 1 and not sample["inference_busy"]
            and physical - sample["system_used_bytes"] >= WORKER_LIMIT + HOST_RESERVE)


def check_memory(base, sample, physical, *, benchmark=True):
    """Stop before 16 GB; overlapping Apple unified-memory counters are not additive."""
    # The launcher may run for hours alongside other apps. Their memory
    # growth and swap reads invalidate a benchmark, not a normal chat.
    deltas = ("wired_bytes", "gpu_in_use_bytes")
    if benchmark:
        deltas += ("system_used_bytes",)
    peak = max(
        sample["process_footprint_bytes"] or 0,
        sample["process_resident_bytes"] or 0,
        *(sample[k] - base[k] for k in deltas),
    )
    if sample["pressure"] != 1 or sample["system_used_bytes"] >= physical - HOST_RESERVE:
        raise RuntimeError("Memory pressure or less than 1 GB host headroom")
    if peak >= WORKER_LIMIT:
        raise RuntimeError(f"15 GB inference safety threshold reached ({peak} bytes)")
    # Reading a page previously swapped out (e.g. another app regaining
    # focus) disqualifies an A/B comparison but isn't new memory pressure.
    if benchmark and any(sample[k] > base[k] for k in ("swapout_bytes", "swap_used_bytes")):
        raise RuntimeError("Detected new swap writes or growth")


class Measure:
    """Single-use context: with Measure(pid=...) as m; inspect m.result after exit.

    Pressure 1=normal, 2=warning, 4=critical; thermal 0=nominal, 1=fair,
    2=serious, 3=critical. Monitor samples are exposed for fail-fast callers.
    """

    def __init__(self, pid=None, sample_interval=1.0):
        if not math.isfinite(sample_interval) or sample_interval < 0.1:
            raise ValueError("sample_interval must be at least 0.1 seconds")
        self.pid = pid
        self.interval = sample_interval
        self.samples = []
        self.error = None
        self.power_samples = []
        self.power_error = None

    def __enter__(self):
        self._drive = internal_reads()
        self._power_process = None
        self._power_thread = None
        self._power_ready = threading.Event()
        self._epoch_offset = time.monotonic() - time.time()
        if shutil.which("macmon"):
            self._power_process = subprocess.Popen(
                ["macmon", "pipe", "-i", str(max(100, round(self.interval * 1000)))],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            self._power_thread = threading.Thread(target=self._read_power, daemon=True)
            self._power_thread.start()
            self._power_ready.wait(max(5, self.interval * 3))
        else:
            self.power_error = "macmon not installed"
        try:
            self.samples.append(_sample(self.pid))
        except BaseException:
            self._finish_power()
            raise
        self._start = time.monotonic()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _read_power(self):
        try:
            for line in self._power_process.stdout:
                point = json.loads(line)
                # Map macmon's capture timestamp into the caller's monotonic
                # clock; receipt time could lag while the process is scheduled.
                stamp = datetime.fromisoformat(point["timestamp"]).timestamp()
                self.power_samples.append(
                    dict(
                        t=stamp + self._epoch_offset,
                        watts=point.get("sys_power"),
                        temp=point.get("temp", {}),
                        gpu_scaled_ratio=point.get("gpu_scaled_ratio"),
                        cpu_scaled_ratio=point.get("cpu_scaled_ratio"),
                        gpu_power=point.get("gpu_power"),
                        ane_power=point.get("ane_power"),
                        gpu_active_ratio=point.get("gpu_active_ratio"),
                        gpu_freq_mhz=point.get("gpu_freq_mhz"),
                    )
                )
                self._power_ready.set()
        except Exception as exc:
            self.power_error = str(exc)
        finally:
            self._power_ready.set()

    def _run(self):
        deadline = self.samples[0]["t"] + self.interval
        while not self._stop.wait(max(0, deadline - time.monotonic())):
            try:
                self.samples.append(_sample(self.pid))
            except Exception as exc:
                self.error = str(exc)
                return
            deadline = max(deadline + self.interval, time.monotonic() + self.interval / 2)

    def wait_idle(self, timeout=240, display=False, warm=False, shared=False):
        """Separate nominal and warm screen-on runs. Never mix thermal states."""
        display = display or warm
        limit = time.monotonic() + timeout
        n = 8 if display else 4
        limits = (
            dict(
                gpu_scaled_ratio=0.14, gpu_freq_mhz=451, gpu_power=0.43, cpu_scaled_ratio=0.15, ane_power=0.1
            )
            if display
            else dict(gpu_scaled_ratio=0.05, gpu_power=0.5, cpu_scaled_ratio=0.20, ane_power=0.5)
        )
        if shared:
            # A live desktop can sit at high GPU clocks even while largely
            # idle. Use duty and power, not clock alone, for diagnostics.
            n = 6
            limits = dict(gpu_scaled_ratio=0.12, gpu_power=0.55, cpu_scaled_ratio=0.25, ane_power=0.1)
        while time.monotonic() < limit:
            last = self.power_samples[-n:]
            if self.error or self.power_error:
                raise RuntimeError(self.error or self.power_error)
            if (
                len(last) == n
                and len(self.samples) >= n
                and all(
                    (s["thermal"] in (0, 1) if shared else s["thermal"] == int(warm))
                    and s["pressure"] == 1
                    and not s["inference_busy"]
                    and s["gpu_in_use_bytes"] < 1.75e9
                    for s in self.samples[-n:]
                )
                and time.monotonic() - last[-1]["t"] < 2 * self.interval
                and all(x[k] is not None and x[k] < v for x in last for k, v in limits.items())
            ):
                return dict(
                    mode="shared" if shared else "warm-display" if warm else "display" if display else "quiet",
                    samples=n,
                    **{k: max(x[k] for x in last) for k in limits},
                )
            time.sleep(self.interval)
        raise RuntimeError("No idle GPU/CPU interval or missing sensor readings")

    def _finish_power(self):
        if self._power_process:
            if self._power_process.poll() is not None:
                self.power_error = self.power_error or "macmon stopped unexpectedly"
            else:
                self._power_process.terminate()
            self._power_process.wait(timeout=5)
            self._power_thread.join()
            self._power_process.stdout.close()

    def energy_between(self, start, stop):
        """Estimated joules over monotonic timestamps inside this context.

        Call after context exit. A monitor error, gap, unavailable power,
        or sampled source/profile change invalidates energy (returns None).
        """
        if not self._start <= start < stop <= self._end:
            return None
        if self.error or self.power_error:
            return None
        first = self.samples[0]
        if (
            first["power_source"] == "unknown"
            or first["power_profile"] is None
            or any(
                x["power_source"] != first["power_source"] or x["power_profile"] != first["power_profile"]
                for x in self.samples
            )
        ):
            return None
        points = [(x["t"], x["watts"]) for x in self.power_samples]
        if sum(start <= t <= stop and _valid_watts(w) for t, w in points) < 2:
            return None
        # Reject gaps across the run so both total and subwindow share validity.
        if _integrate(points, self._start, self._end, self.interval) is None:
            return None
        return _integrate(points, start, stop, self.interval)

    def __exit__(self, kind, exc, trace):
        stop = self._end = time.monotonic()
        self._stop.set()
        self._thread.join()
        try:
            self.samples.append(_sample(self.pid))
        except Exception as exc:
            self.error = str(exc)
        s = self.samples
        start, end = s[0], s[-1]
        self._finish_power()
        sources = sorted({x["power_source"] for x in s})
        energy = self.energy_between(self._start, stop)
        gap = max((b["t"] - a["t"] for a, b in zip(s, s[1:])), default=0)
        profiles_changed = any(x["power_profile"] != start["power_profile"] for x in s)
        r = dict(
            duration_s=stop - self._start,
            samples=len(s),
            competing_inference=any(p["inference_busy"] for p in s),
            max_sample_gap_s=gap,
            coverage_ok=energy is not None and gap <= 2 * self.interval,
            energy_j=energy,
            energy_method="macmon SMC system power; trapezoid estimate",
            power_source=",".join(sources),
            power_samples=sum(_valid_watts(x["watts"]) for x in self.power_samples),
            power_profile_start=start["power_profile"],
            power_profile_end=end["power_profile"],
            power_profile_changed=profiles_changed,
            battery_percent_start=start["battery_percent"],
            battery_percent_end=end["battery_percent"],
            power_error=self.power_error,
            sample_error=self.error,
            pressure_max=max(x["pressure"] for x in s),
            thermal_min=min(x["thermal"] for x in s),
            thermal_max=max(x["thermal"] for x in s),
            swapin_delta_bytes=end["swapin_bytes"] - start["swapin_bytes"],
            swapout_delta_bytes=end["swapout_bytes"] - start["swapout_bytes"],
            process_disk_read_bytes=disk_reads(s),
            internal_nvme_read_bytes=read_delta(self._drive, internal_reads()),
        )
        for key in ("cpu_temp_avg", "gpu_temp_avg"):
            values = [x["temp"].get(key) for x in self.power_samples]
            r[key + "_peak_c"] = max((v for v in values if v is not None), default=None)
        for key in ("gpu_active_ratio", "gpu_freq_mhz", "gpu_scaled_ratio", "cpu_scaled_ratio", "ane_power"):
            values = [
                x[key] for x in self.power_samples if x[key] is not None and self._start <= x["t"] <= stop
            ]
            r[key + "_peak"] = max(values, default=None)
            r[key + "_mean"] = sum(values) / len(values) if values else None
        for field in (
            "system_used_bytes",
            "system_occupied_bytes",
            "wired_bytes",
            "compressed_bytes",
            "swap_used_bytes",
            "process_footprint_bytes",
            "process_resident_bytes",
            "gpu_in_use_bytes",
        ):
            values = [x[field] for x in s if x[field] is not None]
            r[field.removesuffix("_bytes") + "_baseline_bytes"] = start[field]
            r[field.removesuffix("_bytes") + "_peak_bytes"] = max(values, default=None)
        self.result = r
