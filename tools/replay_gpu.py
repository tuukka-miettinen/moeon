"""Optional local amdgpu sampling for HTTP benchmarks."""
import concurrent.futures
import contextlib
from pathlib import Path
import threading
import time


def sensors(device):
    monitors = [p for p in (device / "hwmon").glob("hwmon*")
                if (p / "name").read_text().strip() == "amdgpu"]
    if len(monitors) != 1:
        raise ValueError(f"expected one amdgpu monitor under {device}")
    hw = monitors[0]
    paths = {"watts": (hw / "power1_average", 1_000_000)}
    for path in hw.glob("temp*_label"):
        label = path.read_text().strip()
        if label in ("edge", "junction", "mem"):
            paths[label + "_c"] = (path.with_name(path.name.replace("_label", "_input")), 1000)
    if len(paths) != 4:
        raise ValueError(f"expected edge, junction and mem sensors under {hw}")
    busy = device / "gpu_busy_percent"
    if busy.is_file():
        paths["busy_pct"] = (busy, 1)
    return paths


@contextlib.contextmanager
def sample(card):
    """Bracket the entire burst once, even when multiple clients overlap."""
    if card is None:
        yield None
        return
    paths = sensors(Path(f"/sys/class/drm/card{card}/device"))
    readings = []
    stop = threading.Event()

    def read():
        start = time.monotonic()
        values = {k: int(p.read_text()) / unit for k, (p, unit) in paths.items()}
        readings.append(((start + time.monotonic()) / 2, values))

    def poll():
        while not stop.wait(0.05):
            read()

    read()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        task = pool.submit(poll)
        try:
            yield readings
        finally:
            stop.set()
        task.result()
    read()


def weighted_mean(spans, seconds):
    return {k: sum(dt * row[k] for dt, row in spans) / seconds for k in spans[0][1]}


def high_load(spans):
    """Pool only intervals with a GPU busy reading of at least 95%."""
    seconds = sum(dt for dt, _ in spans)
    if seconds:
        return {"busy_95": dict(seconds=seconds, mean=weighted_mean(spans, seconds))}
    return {}


def summarize(readings, start, end, tokens):
    """Weight each reading by the time it is closest to the active requests."""
    times = [t for t, _ in readings]
    bounds = [start] + [min(end, max(start, (a + b) / 2))
                        for a, b in zip(times, times[1:])] + [end]
    spans = [(b - a, row) for a, b, (_, row) in zip(bounds, bounds[1:], readings) if b > a]
    mean = weighted_mean(spans, end - start)
    peak = {k: max(row[k] for _, row in spans) for k in mean if k.endswith("_c")}
    joules = mean["watts"] * (end - start)
    loaded = [(dt, row) for dt, row in spans if row.get("busy_pct", 0) >= 95]
    return dict(samples=len(spans), mean=mean, peak=peak, joules=joules,
                joules_per_token=joules / tokens if tokens else None, **high_load(loaded))


def total(rows):
    """Pool only complete burst intervals, excluding gaps between bursts."""
    seconds = sum(r["elapsed_s"] for r in rows)
    tokens = sum(q["generated"] for r in rows for q in r["requests"])
    joules = sum(r["gpu"]["joules"] for r in rows)
    mean = weighted_mean([(r["elapsed_s"], r["gpu"]["mean"]) for r in rows], seconds)
    peak = {k: max(r["gpu"]["peak"][k] for r in rows) for k in rows[0]["gpu"]["peak"]}
    loaded = [(b["seconds"], b["mean"]) for r in rows if (b := r["gpu"].get("busy_95"))]
    return dict(seconds=seconds, samples=sum(r["gpu"]["samples"] for r in rows),
                mean=mean, peak=peak, joules=joules,
                joules_per_token=joules / tokens if tokens else None, **high_load(loaded))
