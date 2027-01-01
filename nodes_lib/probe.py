"""The whole chain on a few scans: a check before the full run.

Every step is the one the full run uses, in a folder of its own. The report
gives the time and memory it took, so the cost of the full run can be estimated.
results/verify/slice_sha256.csv then holds a hash of every slice, to compare
with a run on another machine or with an earlier version of the dataset.
"""
import json
import os
import time

from . import evaluation, preprocess
from .annotations import build_index, read_index
from .download import load_rows
from .runinfo import environment, peak_memory_mb
from .verify import run_verification


def say(*words):
    print("[probe]", *words, flush=True)


def flat(counts):
    return ", ".join(f"{k} {v}" for k, v in counts.items() if v)


def run_probe(cfg, patients, progress, commit="unknown"):
    t0 = time.time()
    every = load_rows(cfg, progress)
    rows = [r for r in every if r["patient_id"] in patients]
    build_index(cfg, progress)
    index = read_index(cfg)
    say(f"{len(rows)} of {len(every)} series; series list and index took {time.time() - t0:.0f} s")

    t1, files = time.time(), 0
    for r in rows:
        t = time.time()
        st = preprocess.process_scan(cfg, r, index[r["series_uid"]])
        path = os.path.join(cfg.per_scan_dir, preprocess.scan_key(r) + ".json")
        with open(path, encoding="utf-8") as fh:
            scan = json.load(fh)["scan"]
        files += scan["n_files"]
        say(f"{r['patient_id']} {time.time() - t:5.1f} s {scan['n_files']:4d} files, "
            f"{scan['status']}: {st['positive_slices'] + st['negative_slices']} slices"
            + ("" if scan["z_matches_annotations"] else ", SLICES DO NOT MATCH THE CONTOURS"))
    t_scan = time.time() - t1

    t1 = time.time()
    say("pack:", flat(preprocess.pack(cfg, progress, commit)))
    say("verify:", flat(run_verification(cfg, progress)["status"].value_counts().to_dict()))
    t_pack = time.time() - t1

    t1, rows_e = time.time(), evaluation.evaluation_rows(cfg, rows)
    res = evaluation.process_rows(cfg, rows_e, index, progress)
    if res["failed"]:
        raise RuntimeError(f"evaluation failed: {res['failed']}")
    t_eval = time.time() - t1
    say("evaluation:", flat(evaluation.pack(cfg, progress)))

    total = sum(r["image_count"] for r in every)
    say(f"per-scan step: {t_scan:.0f} s for {files} files, so about "
        f"{t_scan / files * total / 3600:.2f} container hours for all {total}")
    files_e = sum(r["image_count"] for r in rows_e)
    if files_e:
        say(f"evaluation step: {t_eval:.0f} s for {files_e} files")
    say(f"pack and verify: {t_pack:.0f} s")
    env = environment()
    say(f"peak memory {peak_memory_mb()} MB; {env['cpu']}, {env['cpu_count']} CPUs visible; "
        f"{env['system']}, Python {env['python']}")
    say("PROBE PASSED")
