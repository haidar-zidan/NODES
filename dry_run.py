"""Local CPU dry-run of the whole preprocessing pipeline, at small scale.

It calls exactly the functions modal_app.py calls on Modal, so a pass here
means the code path works before any Modal credit is spent. Four real
LIDC-IDRI series are downloaded from TCIA: three that carry a nodule meeting
the inclusion criteria and one with no annotations, so both the positive and
the clean-slice paths run.

    python dry_run.py --root /path/to/empty/dir

Every expected output is then opened, not merely checked for existence, and
dryrun_report.csv records the result. Exit code 0 means the pipeline ran and
every output is readable.
"""
import argparse
import os
import statistics
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

EXPECTED = [
    "manifest.csv",
    "processed/data_flow.csv",
    "processed/split_patients.csv",
    "processed/images_train.npy", "processed/masks_train.npy",
    "processed/bodies_train.npy", "processed/meta_train.csv",
    "processed/images_val.npy", "processed/meta_val.csv",
    "processed/images_test.npy", "processed/meta_test.csv",
    "processed/SHA256SUMS",
    "results/verify/verify_report.csv",
    "results/verify/verify_summary.json",
    "logs/progress_all.csv",
]


def select_series(cfg, rows, n_pos=3, n_clean=1):
    """Smallest series that will actually yield slices: three with a nodule
    that passes every criterion, one with no annotations at all."""
    from nodes_lib.compat import import_pylidc
    pl, _ = import_pylidc(cfg.raw_dir)
    pos, clean = [], []
    for r in sorted(rows, key=lambda r: r["file_size_bytes"]):
        if r["slice_thickness_mm"] > cfg.max_slice_thickness_mm:
            continue
        if r["n_annotations"] == 0:
            if len(clean) < n_clean:
                clean.append(r)
            continue
        if len(pos) >= n_pos or any(p["patient_id"] == r["patient_id"] for p in pos):
            continue
        scan = (pl.query(pl.Scan)
                .filter(pl.Scan.series_instance_uid == r["series_uid"]).first())
        for c in scan.cluster_annotations(verbose=False):
            if (len(c) >= cfg.min_readers
                    and statistics.median(a.diameter for a in c) >= max(cfg.min_diameter_mm, 6)
                    and statistics.median_high(a.malignancy for a in c) >= cfg.min_malignancy):
                pos.append(r)
                break
        if len(pos) >= n_pos and len(clean) >= n_clean:
            break
    return pos + clean


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True, help="empty directory to work in")
    args = ap.parse_args()

    import pandas as pd

    from nodes_lib.config import Config
    from nodes_lib.progress import Progress, merge_progress_logs

    # Small settings, same code paths: four scans, four clean slices each.
    cfg = Config(root=os.path.abspath(args.root), n_clean_slices=4)
    os.makedirs(cfg.root, exist_ok=True)

    def P(stage, worker="main"):
        return Progress(cfg.logs_dir, stage, worker, echo_every_s=1)

    timings, state = [], {}

    def stage(name, fn):
        t0 = time.time()
        print(f"\n========== dry-run stage: {name} ==========", flush=True)
        try:
            fn()
            timings.append((name, "OK", time.time() - t0, ""))
        except Exception as exc:
            traceback.print_exc()
            timings.append((name, "ERROR", time.time() - t0, repr(exc)))
            raise

    def s_import_modal_app():
        import modal_app
        assert modal_app.STAGES == ["download", "preprocess", "verify"], modal_app.STAGES
        src = open(os.path.join(HERE, "modal_app.py")).read()
        assert "gpu=" not in src, "preprocessing needs no GPU"

    def s_download():
        from nodes_lib.download import build_manifest, download_rows
        rows = build_manifest(cfg, P("download_manifest"))
        state["rows"] = select_series(cfg, rows)
        print("selected:", [(r["patient_id"], r["image_count"]) for r in state["rows"]])
        download_rows(cfg, state["rows"], P("download", "w000"))

    def s_preprocess():
        from nodes_lib.preprocess import pack, process_rows
        process_rows(cfg, state["rows"], P("preprocess", "w000"))
        pack(cfg, P("pack"))

    def s_verify():
        from nodes_lib.verify import run_verification
        print(run_verification(cfg, P("verify")).to_string(index=False))

    ok = True
    try:
        for name, fn in (("import_modal_app", s_import_modal_app),
                         ("download", s_download),
                         ("preprocess", s_preprocess),
                         ("verify", s_verify)):
            stage(name, fn)
    except Exception:
        ok = False
    finally:
        out, n = merge_progress_logs(cfg.logs_dir)
        print(f"\nprogress log: {out} ({n} rows)")

    checks = []
    for rel in EXPECTED:
        p = os.path.join(cfg.root, rel)
        size = os.path.getsize(p) if os.path.exists(p) else -1
        status, detail = ("OK" if size > 0 else "MISSING"), size
        # An output that exists but cannot be opened is a failure too.
        if status == "OK":
            try:
                if rel.endswith(".csv"):
                    rows_n = len(pd.read_csv(p))
                    detail = f"{size} B, {rows_n} rows"
                    if rows_n == 0:
                        status = "EMPTY"
                elif rel.endswith(".npy"):
                    import numpy as np
                    arr = np.load(p, mmap_mode="r")
                    detail = f"{size} B, shape {arr.shape}, {arr.dtype}"
                    if arr.shape[0] == 0:
                        status = "EMPTY"
                elif rel.endswith(".json"):
                    import json
                    detail = f"{size} B, keys {sorted(json.load(open(p)))}"
            except Exception as exc:
                status, detail = "UNREADABLE", repr(exc)[:80]
        checks.append({"item": rel, "kind": "output", "status": status, "detail": detail})
    for name, st, sec, err in timings:
        checks.append({"item": name, "kind": "stage", "status": st,
                       "detail": f"{sec:.1f}s {err}".strip()})

    rep = pd.DataFrame(checks)
    rep.to_csv(os.path.join(cfg.root, "dryrun_report.csv"), index=False)
    print("\n" + rep.to_string(index=False))
    bad = rep[rep["status"] != "OK"]
    if not ok or len(bad):
        print(f"\nDRY-RUN FAILED ({len(bad)} problem(s))")
        sys.exit(1)
    print("\nDRY-RUN PASSED")


if __name__ == "__main__":
    main()
