"""What a stage ran on, recorded with the data so a release can be traced."""
import datetime
import importlib.metadata
import os
import platform
import resource


def peak_memory_mb():
    """Highest resident memory of this process so far."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def _cpu_model():
    """Name of the processor. Modal hides the name, but not the numbers behind it."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            lines = fh.read().split("\n\n")[0].splitlines()
    except OSError:
        return platform.processor()
    info = {k.strip(): v.strip() for k, v in (ln.split(":", 1) for ln in lines if ":" in ln)}
    if info.get("model name", "unknown") != "unknown":
        return info["model name"]
    return ", ".join(f"{k} {info[k]}" for k in ("vendor_id", "cpu family", "model") if k in info)


def _distribution():
    try:
        with open("/etc/os-release", encoding="utf-8") as fh:
            return next(ln.split("=", 1)[1].strip().strip('"') for ln in fh
                        if ln.startswith("PRETTY_NAME="))
    except (OSError, StopIteration):
        return platform.platform()


def hardware():
    """Processor and location of this container. `cloud` is empty outside Modal."""
    return {"cpu": _cpu_model(), "cpu_count": os.cpu_count(),
            "cloud": " ".join(os.environ[k] for k in ("MODAL_CLOUD_PROVIDER", "MODAL_REGION")
                              if k in os.environ)}


def environment():
    from . import __version__
    return {"pipeline_version": __version__,
            "built_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "python": platform.python_version(), "system": _distribution(),
            "machine": platform.machine(), **hardware(),
            "packages": {d.metadata["Name"]: d.version for d in
                         sorted(importlib.metadata.distributions(),
                                key=lambda d: d.metadata["Name"].lower())}}
