"""Modal entry point for the NODES dataset pipeline.

Three stages only: download the LIDC-IDRI CT series, preprocess them under the
LUNA16 inclusion criteria, and verify the packed dataset. No stage needs a GPU
or a deep-learning framework.

Usage (from this folder):
    modal run modal_app.py --stage download
    modal run modal_app.py --stage preprocess
    modal run modal_app.py --stage verify
    modal run --detach modal_app.py --stage all

Every stage writes detailed progress to /vol/logs/progress_<stage>*.csv and the
final step merges them into /vol/logs/progress_all.csv. Download results with:
    modal volume get nodes-data logs ./logs
    modal volume get nodes-data processed ./processed
"""
import modal

APP_NAME = "nodes-dataset"
VOL_NAME = "nodes-data"
ROOT = "/vol"
# No GPU anywhere: the pipeline produces data, it does not train on it.
PIP = ["numpy==1.26.4", "scipy==1.13.1", "scikit-image==0.24.0",
       "pandas==2.2.2", "pylidc==0.2.3", "pydicom==2.4.4",
       "SQLAlchemy==1.4.52", "requests==2.32.3",
       # pylidc 0.2.3 imports pkg_resources, which newer setuptools no longer
       # ships. Pin a version that still provides it, or pylidc fails to import.
       "setuptools==78.1.0"]


def _check_imports():
    """Fail at IMAGE BUILD time, not on the first run, if a dependency is
    broken. pylidc is the fragile one: it imports pkg_resources."""
    import numpy as np
    for name, typ in (("int", int), ("float", float), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    import configparser
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser
    import pkg_resources  # noqa: F401
    import pylidc  # noqa: F401
    import pandas, pydicom, scipy, skimage  # noqa: F401
    print("all critical dependencies import cleanly")


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install(*PIP)
         .env({"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1",
               "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
         .run_function(_check_imports)
         .add_local_python_source("nodes_lib"))

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
VOLS = {ROOT: vol}
STAGES = ["download", "preprocess", "verify"]


def _cfg():
    from nodes_lib.config import Config
    return Config(root=ROOT)


def _progress(stage, worker="main"):
    from nodes_lib.progress import Progress
    return Progress(_cfg().logs_dir, stage, worker, on_flush=vol.commit)


def _chunks(rows, size):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


# ------------------------------------------------------- stage 0: download
@app.function(volumes=VOLS, timeout=3600, cpu=2, memory=4096)
def build_manifest_fn():
    from nodes_lib.download import build_manifest
    p = _progress("download_manifest")
    rows = build_manifest(_cfg(), p)
    p.close()
    vol.commit()
    return rows


@app.function(volumes=VOLS, timeout=3600, cpu=1, memory=2048)
def read_manifest_fn():
    vol.reload()
    from nodes_lib.download import read_manifest
    return read_manifest(_cfg())


@app.function(volumes=VOLS, timeout=6 * 3600, cpu=2, memory=4096, max_containers=8,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def download_chunk_fn(rows, worker):
    vol.reload()
    from nodes_lib.download import download_rows
    p = _progress("download", worker)
    download_rows(_cfg(), rows, p)
    p.close()
    vol.commit()
    return len(rows)


# ----------------------------------------------------- stage 1: preprocess
@app.function(volumes=VOLS, timeout=6 * 3600, cpu=4, memory=16384, max_containers=16,
              retries=modal.Retries(max_retries=1, initial_delay=30.0))
def preprocess_chunk_fn(rows, worker):
    vol.reload()
    from nodes_lib.preprocess import process_rows
    p = _progress("preprocess", worker)
    agg = process_rows(_cfg(), rows, p)
    p.close()
    vol.commit()
    return agg


@app.function(volumes=VOLS, timeout=4 * 3600, cpu=4, memory=32768)
def pack_fn():
    vol.reload()
    from nodes_lib.preprocess import pack
    p = _progress("pack")
    agg = pack(_cfg(), p)
    p.close()
    vol.commit()
    return agg


# --------------------------------------------------------- stage 2: verify
@app.function(volumes=VOLS, timeout=3600, cpu=4, memory=16384)
def verify_fn():
    vol.reload()
    from nodes_lib.verify import run_verification
    p = _progress("verify")
    try:
        df = run_verification(_cfg(), p)
    finally:
        p.close()
        vol.commit()
    return df.to_dict("records")


@app.function(volumes=VOLS, timeout=1800, cpu=1, memory=2048)
def merge_logs_fn():
    vol.reload()
    from nodes_lib.progress import merge_progress_logs
    out, n = merge_progress_logs(_cfg().logs_dir)
    vol.commit()
    return out, n


# ------------------------------------------------------------------ driver
@app.local_entrypoint()
def main(stage: str = "all"):
    """stage: one stage, several separated by commas, or all."""
    stages = STAGES if stage == "all" else [s.strip() for s in stage.split(",")]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stage(s) {sorted(unknown)}; "
                         f"choose from {STAGES} or all")
    try:
        for s in stages:
            print(f"========== stage: {s} ==========")
            if s == "download":
                rows = build_manifest_fn.remote()
                jobs = [(c, f"w{i:03d}") for i, c in enumerate(_chunks(rows, 20))]
                print(f"{len(rows)} series in {len(jobs)} chunks")
                for n in download_chunk_fn.starmap(jobs):
                    print(f"  chunk done: {n} series")
            elif s == "preprocess":
                rows = read_manifest_fn.remote()
                jobs = [(c, f"w{i:03d}") for i, c in enumerate(_chunks(rows, 10))]
                for agg in preprocess_chunk_fn.starmap(jobs):
                    print(f"  chunk done: positive={agg['positive_slices']} "
                          f"clean={agg['clean_slices']}")
                print("  pack:", pack_fn.remote())
            elif s == "verify":
                for r in verify_fn.remote():
                    print(f"  {r['status']:5s} {r['check']} = {r['value']}")
    finally:
        out, n = merge_logs_fn.remote()
        print(f"progress log: {out} ({n} rows)")
