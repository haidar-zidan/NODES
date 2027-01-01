"""Modal entry point for the NODES dataset pipeline.

Three stages make the dataset: download the LIDC-IDRI CT series, preprocess
them under the inclusion criteria, and verify the packed result. Two more are
optional: `probe` runs the whole chain on a few scans, in a folder of its own,
and reports the time and memory it took; `evaluation` writes extra test images
that are not part of the dataset. No stage needs a GPU.

Usage (from this folder):
    modal run modal_app.py --stage download
    modal run modal_app.py --stage probe
    modal run --detach modal_app.py --stage preprocess,verify
    modal run --detach modal_app.py --stage all          # the three stages

Everything is written to the Volume named by NODES_VOLUME (nodes-data). CT files
that already sit in another Volume are used from there, mounted read-only:
    NODES_RAW_VOLUME=my-ct-files modal run modal_app.py --stage probe

Every stage writes detailed progress to /vol/logs/progress_<stage>*.csv and the
final step merges them into /vol/logs/progress_all.csv. Add `--save DIR` to get
the tables, reports and logs in DIR when the run ends. The arrays are large, so
they stay in the Volume:
    modal volume get nodes-data processed ./processed
"""
import os

import modal

APP_NAME = "nodes-dataset"
VOL_NAME = os.environ.get("NODES_VOLUME") or "nodes-data"
RAW_VOL_NAME = os.environ.get("NODES_RAW_VOLUME") or ""
ROOT, RAW_ROOT = "/vol", "/raw"
# No GPU anywhere: the pipeline produces data, it does not train on it.
PIP = ["numpy==1.26.4", "scipy==1.13.1", "scikit-image==0.24.0",
       "pandas==2.2.2", "pylidc==0.2.3", "pydicom==2.4.4",
       # pylidc fills the contours with matplotlib, so its version matters too.
       "matplotlib==3.8.4",
       "SQLAlchemy==1.4.52", "requests==2.32.3",
       # pylidc 0.2.3 imports pkg_resources, which newer setuptools no longer
       # ships. Pin a version that still provides it, or pylidc fails to import.
       "setuptools==78.1.0"]
# Patients of the probe: some from every subset, some who are not in the dataset,
# and the awkward cases.
PROBE = [f"LIDC-IDRI-{n}" for n in (
    "0074", "0171", "0208", "0330", "0738", "0805",
    "0060", "0753", "0865", "0942",      # one reader drew a nodule twice
    "0267", "0514", "0672",              # slices not evenly spaced
    "0085", "0146", "0418", "0979",      # several files at one slice position
    "0700", "0078", "0957",              # three reading sessions; thick slices
    "0066")]                             # many slices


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
    import pylidc
    import pandas, pydicom, scipy, skimage  # noqa: F401
    assert pylidc.query(pylidc.Scan).count() == 1018
    print("all critical dependencies import cleanly")


image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install(*PIP)
         .env({"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
         .run_function(_check_imports)
         # The container imports this file again and must find the same names.
         .env({"NODES_VOLUME": VOL_NAME, "NODES_RAW_VOLUME": RAW_VOL_NAME})
         .add_local_python_source(
             "nodes_lib", ignore=~modal.FilePatternMatcher("**/*.py", "**/*.csv")))

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
VOLS = {ROOT: vol}
if RAW_VOL_NAME:
    VOLS[RAW_ROOT] = modal.Volume.from_name(RAW_VOL_NAME).with_mount_options(read_only=True)
STAGES = ["download", "preprocess", "verify"]
OPTIONAL = ["probe", "evaluation"]


def _cfg(folder=""):
    from nodes_lib.config import Config
    return Config(root=ROOT + folder, raw_root=RAW_ROOT if RAW_VOL_NAME else ROOT)


def _progress(stage, worker="main", folder=""):
    from nodes_lib.progress import Progress
    from nodes_lib.runinfo import hardware
    p = Progress(_cfg(folder).logs_dir, stage, worker, on_flush=vol.commit)
    p.info("container", hardware())
    return p


def _chunks(rows, size):
    """(rows, worker name) pairs, the arguments of the chunk functions."""
    return [(rows[i:i + size], f"w{i // size:03d}") for i in range(0, len(rows), size)]


# ------------------------------------------------------- stage 0: download
@app.function(volumes=VOLS, timeout=3600, cpu=2, memory=4096)
def prepare_fn():
    """Series list, annotation files and the index of readers and point marks."""
    vol.reload()
    from nodes_lib.annotations import build_index
    from nodes_lib.download import load_rows
    p = _progress("prepare")
    rows = load_rows(_cfg(), p)
    build_index(_cfg(), p)
    p.close()
    vol.commit()
    return rows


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
@app.function(volumes=VOLS, timeout=6 * 3600, cpu=2, memory=4096, max_containers=16,
              retries=modal.Retries(max_retries=1, initial_delay=30.0))
def preprocess_chunk_fn(rows, worker):
    vol.reload()
    from nodes_lib.annotations import read_index
    from nodes_lib.preprocess import process_rows
    p = _progress("preprocess", worker)
    res = process_rows(_cfg(), rows, read_index(_cfg()), p)
    p.close()
    vol.commit()
    return res


@app.function(volumes=VOLS, timeout=4 * 3600, cpu=4, memory=32768)
def pack_fn(commit):
    vol.reload()
    from nodes_lib.preprocess import pack
    p = _progress("pack")
    agg = pack(_cfg(), p, commit)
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


# ---------------------------------------------------------- optional stages
@app.function(volumes=VOLS, timeout=6 * 3600, cpu=2, memory=4096, max_containers=16,
              retries=modal.Retries(max_retries=1, initial_delay=30.0))
def evaluation_chunk_fn(rows, worker):
    vol.reload()
    from nodes_lib.annotations import read_index
    from nodes_lib.evaluation import process_rows
    p = _progress("evaluation", worker)
    n = process_rows(_cfg(), rows, read_index(_cfg()), p)
    p.close()
    vol.commit()
    return n


@app.function(volumes=VOLS, timeout=4 * 3600, cpu=4, memory=16384)
def evaluation_pack_fn():
    vol.reload()
    from nodes_lib.evaluation import pack
    p = _progress("evaluation_pack")
    res = pack(_cfg(), p)
    p.close()
    vol.commit()
    return res


@app.function(volumes=VOLS, timeout=3600, cpu=2, memory=4096)
def probe_fn(commit):
    """Every step above on a few scans, one after the other, in /vol/probe. The
    container has the size of preprocess_chunk_fn, so its timing carries over."""
    import shutil
    from nodes_lib.probe import run_probe
    vol.reload()
    cfg = _cfg("/probe")
    shutil.rmtree(cfg.root, ignore_errors=True)
    p = _progress("probe", folder="/probe")
    try:
        return run_probe(cfg, PROBE, p, commit)
    finally:
        p.close()
        vol.commit()


@app.function(volumes=VOLS, timeout=1800, cpu=1, memory=2048)
def merge_logs_fn():
    vol.reload()
    from nodes_lib.progress import merge_progress_logs
    out, n = merge_progress_logs(_cfg().logs_dir)
    vol.commit()
    return out, n


# ------------------------------------------------------------------ driver
@app.function(volumes=VOLS, timeout=24 * 3600, cpu=0.25, memory=1024)
def run_fn(stages, commit):
    """Runs the stages in order. It lives on Modal, so with --detach the whole
    chain goes on after the terminal is closed, not only the current call."""
    def gather(results):
        failed = [f for r in results for f in r["failed"]]
        if failed:
            raise RuntimeError(f"{len(failed)} scan(s) failed:\n" + "\n".join(failed[:50]))

    for s in stages:
        print(f"========== stage: {s} ==========")
        if s == "probe":
            probe_fn.remote(commit)
            continue
        if s != "verify":
            rows = prepare_fn.remote()
        if s == "download":
            jobs = _chunks(rows, 20)
            print(f"{len(rows)} series in {len(jobs)} chunks")
            for n in download_chunk_fn.starmap(jobs):
                print(f"  chunk done: {n} series")
        elif s == "preprocess":
            gather(list(preprocess_chunk_fn.starmap(_chunks(rows, 10))))
            print("  pack:", pack_fn.remote(commit))
        elif s == "verify":
            for r in verify_fn.remote():
                print(f"  {r['status']:5s} {r['check']} = {r['value']}")
        elif s == "evaluation":
            from nodes_lib.evaluation import evaluation_rows
            vol.reload()                        # the split that pack_fn just wrote
            gather(list(evaluation_chunk_fn.starmap(
                _chunks(evaluation_rows(_cfg(), rows), 10))))
            print("  pack:", evaluation_pack_fn.remote())
    out, n = merge_logs_fn.remote()
    print(f"progress log: {out} ({n} rows)")
    print("ALL STAGES DONE: " + ", ".join(stages))
    vol.reload()
    return {**(_reports("") if set(stages) - {"probe"} else {}),
            **(_reports("/probe") if "probe" in stages else {})}


def _reports(folder):
    """{path in the Volume: content} of every table, report and log of a run."""
    from pathlib import Path
    top = Path(_cfg(folder).root)
    found = [*top.glob("processed/*"), *top.glob("evaluation/*"), *top.glob("results/*/*"),
             *top.glob("logs/progress_all.csv"), *top.glob("logs/progress_probe.csv")]
    return {f"{folder}/{p.relative_to(top)}".lstrip("/"): p.read_bytes() for p in found
            if p.is_file() and p.suffix in (".csv", ".json", "")}


def _commit():
    """(commit of this checkout, whether files differ from it)."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))

    def git(*args):
        return subprocess.run(["git", "-C", here, *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


@app.local_entrypoint()
def main(stage: str = "all", save: str = "", allow_dirty: bool = False):
    """stage: one stage, several separated by commas, or all. save: a local folder
    for the tables, reports and logs."""
    stages = STAGES if stage == "all" else [s.strip() for s in stage.split(",")]
    unknown = set(stages) - set(STAGES + OPTIONAL)
    if unknown:
        raise SystemExit(f"unknown stage(s) {sorted(unknown)}; "
                         f"choose from {STAGES + OPTIONAL} or all")
    if "download" in stages and RAW_VOL_NAME:
        raise SystemExit(f"the CT files come from the Volume {RAW_VOL_NAME}, which is mounted "
                         "read-only: leave the download stage out")
    commit, dirty = _commit()
    if "preprocess" in stages and dirty and not allow_dirty:
        raise SystemExit("this folder has changes that are not committed, so the dataset could "
                         "not be traced to a commit. Commit them, or add --allow-dirty")
    print(f"commit {commit}{' with uncommitted changes' if dirty else ''}, output Volume {VOL_NAME}"
          + (f", CT files from {RAW_VOL_NAME} (read-only)" if RAW_VOL_NAME else ""))
    files = run_fn.remote(stages, commit + ("-dirty" if dirty else ""))
    for name, content in files.items() if save else ():
        path = os.path.join(save, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(content)
    if save:
        print(f"{len(files)} tables, reports and logs saved in {save}")
