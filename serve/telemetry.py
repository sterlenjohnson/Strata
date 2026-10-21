"""serve/telemetry.py - hardware readings for the web app's Monitor tab (idea from PR #22 by code-martin).

A background thread samples once a second and keeps the last 60 readings of each series for the sparklines:
- GPU: NVIDIA's own NVML library (nvml.dll / libnvidia-ml.so.1, installed with every driver) through ctypes, so no
  pip package is needed: load, VRAM, temperature (core and memory), power and its limit, the time the card has spent
  held down at that limit, the SM and memory clocks, why they are held down (NVML's throttle reasons), BAR1, the PCIe
  link, its throughput and its replay counter.
- Host (Linux): pressure stall times, CPU steal, swap and major-fault rates, and what machine this actually is - the
  readings a guest cannot get from inside itself about the host underneath it.
- CPU, RAM, disk: `psutil` when it is installed (setup installs it); without it the CPU and RAM readings fall back to
  the OS (Windows GlobalMemoryStatusEx / GetSystemTimes, Linux /proc) and the disk rate is absent.
Anything that cannot be read is None; nothing here can stop the server.
"""
from __future__ import annotations

import collections
import ctypes
import os
import platform
import sys
import threading
import time

HISTORY = 60

# NVML's clock-throttle reasons: why the card is not running at its maximum clocks right now.  A series of
# "sw_power_cap" means the power limit is what holds it down (nvidia-smi -pl raises it); "hw_slowdown"/"hw_thermal"
# mean the card is protecting itself, which no setting can undo.  The first nine are in CUDA 12.6's nvml.h; the
# driver here (615.71) also reports the two past 0x100, which nvidia-smi decodes as "Board Limit" and "Reliability".
THROTTLE_REASONS = ((0x1, "idle"), (0x2, "app_clocks"), (0x4, "sw_power_cap"), (0x8, "hw_slowdown"),
                    (0x10, "sync_boost"), (0x20, "sw_thermal"), (0x40, "hw_thermal"), (0x80, "hw_power_brake"),
                    (0x100, "display_clock"), (0x200, "board_limit"), (0x400, "reliability"))


def throttle_names(bits):
    """NVML's throttle bitmask as names; a bit this table does not know is kept as "0x..." so nothing is lost."""
    if bits is None:
        return None
    names, known = [], 0
    for b, n in THROTTLE_REASONS:
        known |= b
        if bits & b:
            names.append(n)
    if bits & ~known:
        names.append(f"0x{bits & ~known:x}")
    return names


# ------------------------------------------------------------------------------------------------ NVML
class _Nvml:
    class Util(ctypes.Structure):
        _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

    class Mem(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    class Violation(ctypes.Structure):                 # nvmlViolationTime_t: ns held down by a performance policy
        _fields_ = [("reference", ctypes.c_ulonglong), ("violation_ns", ctypes.c_ulonglong)]

    class Bar1(ctypes.Structure):                      # nvmlBAR1Memory_t: the window the host maps GPU memory in
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

    def __init__(self, index=0):
        self.lib = self.dev = None
        names = ["nvml.dll", os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"),
                                          "NVIDIA Corporation", "NVSMI", "nvml.dll")] if os.name == "nt" \
            else ["libnvidia-ml.so.1", "libnvidia-ml.so"]
        for n in names:
            try:
                self.lib = ctypes.CDLL(n)
                break
            except OSError:
                continue
        if self.lib is None:
            return
        try:
            init = getattr(self.lib, "nvmlInit_v2", None) or self.lib.nvmlInit
            if init() != 0:
                self.lib = None
                return
            h = ctypes.c_void_p()
            get = getattr(self.lib, "nvmlDeviceGetHandleByIndex_v2", None) or self.lib.nvmlDeviceGetHandleByIndex
            if get(ctypes.c_uint(index), ctypes.byref(h)) != 0:
                self.lib = None
                return
            self.dev = h
        except (AttributeError, OSError):
            self.lib = None

    def ok(self):
        return self.lib is not None and self.dev is not None

    def _uint(self, fn, *args):
        v = ctypes.c_uint()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def _u64(self, fn, *args):
        v = ctypes.c_ulonglong()
        try:
            return v.value if getattr(self.lib, fn)(self.dev, *args, ctypes.byref(v)) == 0 else None
        except (AttributeError, OSError):
            return None

    def name(self):
        buf = ctypes.create_string_buffer(96)
        try:
            if self.lib.nvmlDeviceGetName(self.dev, buf, ctypes.c_uint(96)) == 0:
                return buf.value.decode(errors="replace")
        except (AttributeError, OSError):
            pass
        return None

    def read(self):
        out = {}
        u = self.Util()
        try:
            if self.lib.nvmlDeviceGetUtilizationRates(self.dev, ctypes.byref(u)) == 0:
                out["util"] = u.gpu
        except (AttributeError, OSError):
            pass
        m = self.Mem()
        try:
            if self.lib.nvmlDeviceGetMemoryInfo(self.dev, ctypes.byref(m)) == 0:
                out["mem_used"], out["mem_total"] = m.used, m.total
        except (AttributeError, OSError):
            pass
        out["temp"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(0))          # NVML_TEMPERATURE_GPU
        mw = self._uint("nvmlDeviceGetPowerUsage")
        out["power"] = mw / 1000.0 if mw is not None else None
        lim = self._uint("nvmlDeviceGetEnforcedPowerLimit")
        out["power_limit"] = lim / 1000.0 if lim is not None else None
        out["pcie_gen"] = self._uint("nvmlDeviceGetCurrPcieLinkGeneration")        # drops at idle (power saving)
        out["pcie_gen_max"] = self._uint("nvmlDeviceGetMaxPcieLinkGeneration")
        out["pcie_width"] = self._uint("nvmlDeviceGetCurrPcieLinkWidth")
        rx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(1))                 # NVML_PCIE_UTIL_RX_BYTES, KB/s
        tx = self._uint("nvmlDeviceGetPcieThroughput", ctypes.c_uint(0))
        out["pcie_rx_mb"] = rx / 1024.0 if rx is not None else None
        out["pcie_tx_mb"] = tx / 1024.0 if tx is not None else None
        out["pcie_replay"] = self._uint("nvmlDeviceGetPcieReplayCounter")
        out["clock_sm"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(1))         # NVML_CLOCK_SM
        out["clock_mem"] = self._uint("nvmlDeviceGetClockInfo", ctypes.c_uint(2))        # NVML_CLOCK_MEM
        out["temp_mem"] = self._uint("nvmlDeviceGetTemperature", ctypes.c_uint(1))       # NVML_TEMPERATURE_MEMORY
        out["throttle_bits"] = self._u64("nvmlDeviceGetCurrentClocksThrottleReasons")
        out["throttle"] = throttle_names(out["throttle_bits"])
        out["power_violation_ms"] = self.violation_ms()
        b1 = self.Bar1()
        try:
            if self.lib.nvmlDeviceGetBAR1MemoryInfo(self.dev, ctypes.byref(b1)) == 0:
                out["bar1_used"], out["bar1_total"] = b1.used, b1.total
        except (AttributeError, OSError):
            pass
        return out

    def violation_ms(self):
        """Milliseconds this card has spent held below its clocks by the power policy since the driver loaded."""
        v = self.Violation()
        try:
            if self.lib.nvmlDeviceGetViolationStatus(self.dev, ctypes.c_uint(0), ctypes.byref(v)) == 0:
                return v.violation_ns / 1e6
        except (AttributeError, OSError):
            pass
        return None

    def static(self):
        """What does not change: the clock ceilings and the power limit's range (minimum, default, maximum)."""
        out = {"clock_sm_max": self._uint("nvmlDeviceGetMaxClockInfo", ctypes.c_uint(1)),
               "clock_mem_max": self._uint("nvmlDeviceGetMaxClockInfo", ctypes.c_uint(2))}
        lo, hi, df = (ctypes.c_uint() for _ in range(3))
        try:
            # the constraints' third slot reads 0 on this driver (615.71), so the default is asked for on its own
            if self.lib.nvmlDeviceGetPowerManagementLimitConstraints(self.dev, ctypes.byref(lo), ctypes.byref(hi),
                                                                     ctypes.byref(df)) == 0:
                out["power_min"], out["power_max"] = lo.value / 1000.0, hi.value / 1000.0
            if self.lib.nvmlDeviceGetPowerManagementDefaultLimit(self.dev, ctypes.byref(df)) == 0:
                out["power_default"] = df.value / 1000.0
        except (AttributeError, OSError):
            pass
        return out


# ------------------------------------------------------------------------------------------------ CPU / RAM
def _cpu_name():
    if os.name == "nt":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


class _CpuRamFallback:
    """CPU load and RAM without psutil."""

    def __init__(self):
        self.prev = self._times()

    def _times(self):
        if os.name == "nt":
            idle, kern, user = (ctypes.c_ulonglong() for _ in range(3))
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return idle.value, kern.value + user.value           # kernel time includes idle
            return None
        try:
            f = [int(x) for x in open("/proc/stat").readline().split()[1:]]
            return f[3] + f[4], sum(f)
        except (OSError, ValueError):
            return None

    def cpu(self):
        cur = self._times()
        prev, self.prev = self.prev, cur
        if not cur or not prev or cur[1] == prev[1]:
            return None
        return max(0.0, min(100.0, 100.0 * (1 - (cur[0] - prev[0]) / (cur[1] - prev[1]))))

    @staticmethod
    def ram():
        if os.name == "nt":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullTotalPhys - m.ullAvailPhys, m.ullTotalPhys
            return None, None
        try:
            info = dict(line.split(":", 1) for line in open("/proc/meminfo"))
            total = int(info["MemTotal"].split()[0]) * 1024
            avail = int(info["MemAvailable"].split()[0]) * 1024
            return total - avail, total
        except (OSError, KeyError, ValueError):
            return None, None


# ------------------------------------------------------------------------------------------------ host (Linux)
class _Linux:
    """What the kernel knows and NVML does not: pressure stall times, CPU steal, swap and major-fault rates.

    Inside a virtual machine these are the only readings that show the machine underneath - steal is the hypervisor
    taking the CPU away, the io and memory stalls are the host's disks and its reclaim - and they are the first place
    contention shows on bare metal too.  All of it is /proc, so anything absent is simply left out."""

    PAGE_KB = 4

    def __init__(self):
        self.prev = None

    @staticmethod
    def _pressure(path):
        out = {}
        try:
            for line in open(path, encoding="utf-8", errors="replace"):
                f = line.split()
                avg = next((x for x in f[1:] if x.startswith("avg10=")), None) if len(f) >= 2 else None
                if avg:
                    out[f[0]] = float(avg[6:])
        except (OSError, ValueError):
            pass
        return out

    @staticmethod
    def _counters():
        try:
            f = [int(x) for x in open("/proc/stat", encoding="utf-8").readline().split()[1:]]
            cpu = (sum(f), f[7])                       # the whole CPU line, and steal on its own
        except (OSError, IndexError, ValueError):
            cpu = None
        vm = {}
        try:
            for line in open("/proc/vmstat", encoding="utf-8"):
                k, _, v = line.partition(" ")
                if k in ("pswpin", "pswpout", "pgmajfault"):
                    vm[k] = int(v)
        except (OSError, ValueError):
            pass
        return cpu, vm

    def read(self):
        now = time.time()
        out = {}
        for key, path in (("psi_cpu", "/proc/pressure/cpu"), ("psi_mem", "/proc/pressure/memory"),
                          ("psi_io", "/proc/pressure/io")):
            out.update({f"{key}_{k}": v for k, v in self._pressure(path).items()})
        cpu, vm = self._counters()
        prev, self.prev = self.prev, (now, cpu, vm)
        if prev:
            dt = now - prev[0]
            if dt > 0 and cpu and prev[1] and cpu[0] > prev[1][0]:
                out["steal"] = round(100.0 * (cpu[1] - prev[1][1]) / (cpu[0] - prev[1][0]), 2)
            if dt > 0 and prev[2]:
                out["swap_in_mb"] = round((vm.get("pswpin", 0) - prev[2].get("pswpin", 0)) * self.PAGE_KB / 1024 / dt, 2)
                out["swap_out_mb"] = round((vm.get("pswpout", 0) - prev[2].get("pswpout", 0)) * self.PAGE_KB / 1024 / dt, 2)
                out["majflt"] = round((vm.get("pgmajfault", 0) - prev[2].get("pgmajfault", 0)) / dt, 1)
        try:
            info = dict(line.split(":", 1) for line in open("/proc/meminfo", encoding="utf-8"))
            total = int(info["SwapTotal"].split()[0]) * 1024
            if total:
                out["swap_used"] = total - int(info["SwapFree"].split()[0]) * 1024
                out["swap_total"] = total
        except (OSError, KeyError, ValueError):
            pass
        return out


# ------------------------------------------------------------------------------------------------ the sampler
class Telemetry:
    def __init__(self, extra=None, gpu_index=0, gpu_indices=None):
        """`extra()` -> dict of more series to record each second (the server's tok/s).  `gpu_index`: the card the
        engine runs on, numbered as nvidia-smi and NVML number them (by PCI bus); `gpu_indices`: all of them when
        the model is split across several (issue #112) - the gpu_* readings are then their total (memory, power,
        PCIe traffic), mean (load) or hottest (temperature), and "gpus" has each card's own."""
        self.extra = extra
        self.lock = threading.Lock()
        self.now: dict = {}
        self.hist = collections.defaultdict(lambda: collections.deque(maxlen=HISTORY))
        idx = list(gpu_indices) if gpu_indices and len(gpu_indices) > 1 else [gpu_index]
        self.gpus = [(i, _Nvml(i)) for i in idx]
        self.gpus = [(i, g) for i, g in self.gpus if g.ok()] or self.gpus[:1]
        self.gpu = self.gpus[0][1]
        try:
            import psutil  # noqa: F401
            self.ps = sys.modules["psutil"]
        except ImportError:
            self.ps = None
        self.fallback = _CpuRamFallback()
        self.static = {
            "gpu_name": " + ".join(g.name() or "?" for _, g in self.gpus) if self.gpu.ok() else None,
            "gpu_count": len(self.gpus),
            "cpu_name": _cpu_name(),
            "cores": (self.ps.cpu_count(logical=False) if self.ps else None) or None,
            "threads": os.cpu_count(),
            "psutil": self.ps is not None,
        }
        self.linux = _Linux() if sys.platform.startswith("linux") else None
        self.static.update(self._host_static())
        if self.gpu.ok():
            self.static.update({f"gpu_{k}": v for k, v in self.gpu.static().items()})
        self._disk_prev = None
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _host_static():
        """The kernel, and what this machine actually is: in a virtual machine the host decides the real clocks."""
        out = {"kernel": platform.release(), "machine": platform.machine()}
        for key, path in (("vm", "/sys/class/dmi/id/product_name"), ("vm_vendor", "/sys/class/dmi/id/sys_vendor")):
            try:
                out[key] = open(path, encoding="utf-8", errors="replace").read().strip() or None
            except OSError:
                pass
        return out

    def _disk(self):
        if not self.ps:
            return None, None
        try:
            c = self.ps.disk_io_counters()
        except (OSError, RuntimeError):
            return None, None
        t = time.time()
        prev, self._disk_prev = self._disk_prev, (t, c.read_bytes, c.write_bytes)
        if prev is None or t <= prev[0]:
            return None, None
        dt = t - prev[0]
        return (c.read_bytes - prev[1]) / dt / 2**20, (c.write_bytes - prev[2]) / dt / 2**20

    def sample(self):
        s = {}
        if self.gpu.ok():
            reads = [(i, g.read()) for i, g in self.gpus]
            g = dict(reads[0][1])
            if len(reads) > 1:
                def vals(k):
                    return [r[k] for _, r in reads if r.get(k) is not None]
                for k in ("mem_used", "mem_total", "power", "power_limit", "pcie_rx_mb", "pcie_tx_mb"):
                    v = vals(k)
                    g[k] = sum(v) if v else None
                u = vals("util")
                g["util"] = sum(u) / len(u) if u else None
                t = vals("temp")
                g["temp"] = max(t) if t else None
                s["gpus"] = [{"index": i, "util": r.get("util"), "mem_used": r.get("mem_used"),
                              "mem_total": r.get("mem_total"), "temp": r.get("temp"), "power": r.get("power"),
                              "clock_sm": r.get("clock_sm"), "throttle": r.get("throttle")}
                             for i, r in reads]
            s.update({f"gpu_{k}": v for k, v in g.items()})
        if self.ps:
            try:
                s["cpu"] = self.ps.cpu_percent(interval=None)
                vm = self.ps.virtual_memory()
                s["ram_used"], s["ram_total"] = vm.total - vm.available, vm.total
            except (OSError, RuntimeError):
                pass
        else:
            s["cpu"] = self.fallback.cpu()
            s["ram_used"], s["ram_total"] = self.fallback.ram()
        s["disk_read_mb"], s["disk_write_mb"] = self._disk()
        if self.linux:
            try:
                s.update(self.linux.read())
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                pass
        if self.extra:
            try:
                s.update(self.extra())
            except Exception:  # noqa: BLE001 - telemetry must never take the server down
                pass
        return s

    def _loop(self):
        while True:
            s = self.sample()
            with self.lock:
                self.now = s
                for k in ("gpu_util", "gpu_mem_used", "gpu_temp", "gpu_temp_mem", "gpu_power", "gpu_clock_sm",
                          "gpu_clock_mem", "gpu_power_violation_ms", "gpu_bar1_used", "gpu_pcie_rx_mb",
                          "gpu_pcie_tx_mb", "cpu", "ram_used", "swap_used", "steal", "psi_cpu_some", "psi_mem_some",
                          "psi_io_some", "disk_read_mb", "tok_s", "tok_s_mean", "expert_hit", "draft_accept"):
                    v = s.get(k)
                    self.hist[k].append(round(v, 2) if isinstance(v, float) else v)
            time.sleep(1.0)

    def snapshot(self):
        with self.lock:
            return {"now": dict(self.now), "history": {k: list(v) for k, v in self.hist.items()},
                    "static": dict(self.static)}
