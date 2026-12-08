"""Watch CPU, RAM, disk and GPU once a second while a local model loads and runs.

    python monitor.py                 # print a row per second; Ctrl+C to stop
    python monitor.py --csv run1.csv  # also save the rows (to outputs/, gitignored)

RAM columns match Task Manager -> Performance -> Memory:
    in use  = total - available - modified
    cached  = standby + modified   (file pages Windows keeps in RAM, e.g. a model file read from disk)
    free    = free and zeroed pages (nothing in them)
Shared GPU memory is system RAM the GPU has borrowed (Task Manager's "Shared GPU memory").

Windows tools only, no packages: typeperf (Windows performance counters) and nvidia-smi.
"""
import argparse
import csv
import ctypes
import re
import subprocess
import threading
import time
from pathlib import Path

GB = 1024 ** 3
MB = 1024 ** 2

COUNTERS = {
    "cpu": r"\Processor Information(_Total)\% Processor Utility",
    "available": r"\Memory\Available Bytes",
    "modified": r"\Memory\Modified Page List Bytes",
    "standby_core": r"\Memory\Standby Cache Core Bytes",
    "standby_normal": r"\Memory\Standby Cache Normal Priority Bytes",
    "standby_reserve": r"\Memory\Standby Cache Reserve Bytes",
    "free": r"\Memory\Free & Zero Page List Bytes",
    "disk_read": r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
    "disk_write": r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
    "gpu_shared": r"\GPU Adapter Memory(*)\Shared Usage",  # one column per adapter; summed
}


def total_ram():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
                    ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
                    ("avail_extended", ctypes.c_ulonglong)]
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total_phys


class Gpu(threading.Thread):
    """Keeps the latest nvidia-smi reading: utilisation % and dedicated memory used."""
    def __init__(self, interval_ms):
        super().__init__(daemon=True)
        self.util, self.vram = float("nan"), float("nan")
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits",
             f"-lms={interval_ms}"], stdout=subprocess.PIPE, text=True)

    def run(self):
        for line in self.proc.stdout:
            try:
                util, used_mb = (float(x) for x in line.split(","))
                self.util, self.vram = util, used_mb * MB
            except ValueError:
                pass


def counter_rows(interval):
    """Yields one {name: value} dict per typeperf sample."""
    proc = subprocess.Popen(["typeperf", *COUNTERS.values(), "-si", str(interval)],
                            stdout=subprocess.PIPE, text=True)
    def without_instance(path):  # "\GPU Adapter Memory(luid_...)\Shared Usage" -> "\GPU Adapter Memory\Shared Usage"
        return re.sub(r"\([^)]*\)", "", path)

    columns = None
    for row in csv.reader(proc.stdout):
        if not row:
            continue
        if row[0].startswith("(PDH"):
            # header row: "\\MACHINE\Memory\Available Bytes", ... -> our short names
            columns = [next((name for name, path in COUNTERS.items()
                             if without_instance(header).endswith(without_instance(path))), None)
                       for header in row[1:]]
            continue
        if columns is None or len(row) != len(columns) + 1:
            continue
        values = {}
        for name, raw in zip(columns, row[1:]):
            try:
                value = float(raw)
            except ValueError:
                value = 0.0  # rate counters are blank in the first sample
            values[name] = values.get(name, 0.0) + value
        yield values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--interval", type=int, default=1, help="seconds between rows")
    parser.add_argument("--csv", help="file name to save the rows to, inside outputs/")
    args = parser.parse_args()

    total = total_ram()
    gpu = Gpu(args.interval * 1000)
    gpu.start()

    fields = ["time", "seconds", "cpu %", "RAM in use GB", "RAM cached GB", "RAM free GB",
              "disk read MB/s", "disk write MB/s", "GPU %", "VRAM GB", "shared GPU GB"]
    writer, out = None, None
    if args.csv:
        path = Path(__file__).parent / "outputs" / args.csv
        path.parent.mkdir(exist_ok=True)
        out = open(path, "w", newline="")
        writer = csv.writer(out)
        writer.writerow(fields)
        print(f"saving to {path}")

    print(f"total RAM {total / GB:.1f} GB; Ctrl+C to stop")
    print("{:>8} {:>6} {:>6} {:>7} {:>7} {:>6} {:>8} {:>8} {:>6} {:>6} {:>7}".format(
        "time", "sec", "cpu%", "in use", "cached", "free", "read", "write", "gpu%", "vram", "shared"))
    print("{:>8} {:>6} {:>6} {:>7} {:>7} {:>6} {:>8} {:>8} {:>6} {:>6} {:>7}".format(
        "", "", "", "GB", "GB", "GB", "MB/s", "MB/s", "", "GB", "GB"))
    start = time.perf_counter()
    try:
        for c in counter_rows(args.interval):
            standby = c["standby_core"] + c["standby_normal"] + c["standby_reserve"]
            row = [time.strftime("%H:%M:%S"), round(time.perf_counter() - start),
                   min(c["cpu"], 100.0),
                   (total - c["available"] - c["modified"]) / GB,
                   (standby + c["modified"]) / GB,
                   c["free"] / GB,
                   c["disk_read"] / MB, c["disk_write"] / MB,
                   gpu.util, gpu.vram / GB, c["gpu_shared"] / GB]
            print("{:>8} {:>6} {:>6.0f} {:>7.1f} {:>7.1f} {:>6.1f} {:>8.0f} {:>8.0f} {:>6.0f} {:>6.1f} {:>7.1f}".format(*row))
            if writer:
                writer.writerow([row[0], row[1]] + [round(x, 2) for x in row[2:]])
                out.flush()
    except KeyboardInterrupt:
        pass
    finally:
        gpu.proc.terminate()
        if out:
            out.close()


if __name__ == "__main__":
    main()
