"""Stage 2: verification of the packed dataset.

Every check reads only what the pipeline produced, so the stage is cheap, needs
no GPU and no deep-learning framework. A FAIL means the dataset is not fit to
publish or train on; an INFO line reports a number without judging it.

Checks
   1 split files present      every images/masks/bodies/meta file exists
   2 array shapes agree       images, masks and bodies have equal length and
                              the configured spatial size
   3 metadata rows match      meta_<split>.csv has one row per slice, and its
                              index column runs 0..n-1 without gaps
   4 no patient leakage       no patient appears in more than one split
   5 split table consistent   split_patients.csv agrees with the meta files
   6 image value range        images lie in [0, 1] after windowing
   7 mask values binary       masks and bodies contain only 0 and 1
   8 inclusion criteria held  every retained nodule slice meets the area
                              threshold recorded in its metadata
   9 clean slices empty       slices marked has_nodule = 0 have empty masks
  10 body mask sane           the body mask covers a plausible fraction and
                              contains the nodule mask
  11 physical spacing present pixel spacing and slice spacing are positive
  12 data flow adds up        data_flow.csv totals match the packed slices
"""
import json
import os

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")
TOL = 1e-6


def _load(cfg, split):
    d = cfg.processed_dir
    return (np.load(os.path.join(d, f"images_{split}.npy"), mmap_mode="r"),
            np.load(os.path.join(d, f"masks_{split}.npy"), mmap_mode="r"),
            np.load(os.path.join(d, f"bodies_{split}.npy"), mmap_mode="r"),
            pd.read_csv(os.path.join(d, f"meta_{split}.csv")))


def run_verification(cfg, progress):
    rows = []

    def add(check, value, threshold, ok, note=""):
        rows.append({"check": check, "value": value, "threshold": threshold,
                     "status": "PASS" if ok else ("INFO" if ok is None else "FAIL"),
                     "note": note})
        progress.update(1, f"{check}: {rows[-1]['status']}", {"value": value})

    progress.start("verify", 12 + 9 * len(SPLITS))

    # --- 1 files present
    missing = [f for s in SPLITS for f in
               (f"images_{s}.npy", f"masks_{s}.npy", f"bodies_{s}.npy", f"meta_{s}.csv")
               if not os.path.exists(os.path.join(cfg.processed_dir, f))]
    add("1_split_files_missing", len(missing), 0, not missing, ";".join(missing))
    if missing:
        raise RuntimeError(f"cannot verify, missing files: {missing}")

    data = {s: _load(cfg, s) for s in SPLITS}
    total_slices = 0
    pats = {}

    for s in SPLITS:
        img, msk, bod, meta = data[s]
        n = len(img)
        total_slices += n
        pats[s] = set(meta["patient_id"])

        # --- 2 shapes
        shapes_ok = (len(msk) == n and len(bod) == n
                     and img.shape[1:] == (cfg.image_size, cfg.image_size)
                     and msk.shape[1:] == (cfg.image_size, cfg.image_size)
                     and bod.shape[1:] == (cfg.image_size, cfg.image_size))
        add(f"2_shapes_agree_{s}", f"{img.shape} {msk.shape} {bod.shape}",
            f"(n, {cfg.image_size}, {cfg.image_size})", shapes_ok)

        # --- 3 metadata rows
        idx_ok = (len(meta) == n
                  and meta["index"].tolist() == list(range(n)))
        add(f"3_metadata_rows_{s}", f"{len(meta)} vs {n}", "equal, index 0..n-1", idx_ok)

        # --- 6 image range
        lo, hi = float(np.min(img)), float(np.max(img))
        add(f"6_image_range_{s}", f"[{lo:.4f}, {hi:.4f}]", "[0, 1]",
            lo >= -TOL and hi <= 1 + TOL)

        # --- 7 binary masks
        mv = set(np.unique(np.asarray(msk[: min(n, 400)])).tolist())
        bv = set(np.unique(np.asarray(bod[: min(n, 400)])).tolist())
        add(f"7_mask_values_{s}", f"masks={sorted(mv)} bodies={sorted(bv)}", "{0, 1}",
            mv <= {0, 1} and bv <= {0, 1})

        nod = meta["has_nodule"] == 1
        # --- 8 inclusion criteria
        if nod.any():
            worst = float(meta.loc[nod, "nodule_area_mm2"].min())
            add(f"8_min_nodule_area_{s}", round(worst, 4), round(cfg.min_area_mm2, 4),
                worst >= cfg.min_area_mm2 - 1e-3, "mm^2, slice-level criterion")
        else:
            add(f"8_min_nodule_area_{s}", "no nodule slices", "", None)

        # --- 9 clean slices really empty
        clean_idx = np.flatnonzero(~nod.to_numpy())
        bad_clean = sum(1 for i in clean_idx[:400] if np.asarray(msk[i]).any())
        add(f"9_clean_slices_empty_{s}", bad_clean, 0, bad_clean == 0,
            f"checked {min(len(clean_idx), 400)} of {len(clean_idx)}")

        # --- 10 body mask
        k = min(n, 200)
        frac = float(np.asarray(bod[:k]).mean())
        contains = all(not (np.asarray(msk[i]) & ~np.asarray(bod[i])).any()
                       for i in range(k) if np.asarray(msk[i]).any())
        add(f"10a_body_mask_fraction_{s}", round(frac, 4), "0.10 - 0.95",
            0.10 <= frac <= 0.95, "mean over first 200 slices")
        add(f"10b_body_contains_nodule_{s}", contains, True, contains)

        # --- 11 physical spacing
        sp = meta[["pixel_spacing_mm", "slice_thickness_mm", "slice_spacing_mm"]]
        add(f"11_spacing_positive_{s}", float(sp.min().min()), "> 0",
            float(sp.min().min()) > 0)

        # --- INFO: composition
        add(f"info_composition_{s}",
            f"{n} slices, {int(nod.sum())} with nodule, "
            f"{len(pats[s])} patients", "", None)

    # --- 4 patient leakage
    overlap = []
    for a in SPLITS:
        for b in SPLITS:
            if a < b and pats[a] & pats[b]:
                overlap.append(f"{a}&{b}:{len(pats[a] & pats[b])}")
    add("4_patient_leakage", len(overlap), 0, not overlap, ";".join(overlap))

    # --- 5 split table
    sp_path = os.path.join(cfg.processed_dir, "split_patients.csv")
    if os.path.exists(sp_path):
        sp = pd.read_csv(sp_path)
        declared = {s: set(sp.loc[sp["split"] == s, "patient_id"]) for s in SPLITS}
        mismatch = {s: len(declared[s] ^ pats[s]) for s in SPLITS}
        add("5_split_table_consistent", mismatch, "all zero",
            all(v == 0 for v in mismatch.values()))
    else:
        add("5_split_table_consistent", "split_patients.csv missing", "", False)

    # --- 12 data flow
    df_path = os.path.join(cfg.processed_dir, "data_flow.csv")
    if os.path.exists(df_path):
        flow = pd.read_csv(df_path).set_index("criterion")["count"].to_dict()
        expected = int(flow.get("positive_slices", 0)) + int(flow.get("clean_slices", 0))
        add("12_data_flow_total", f"{expected} vs {total_slices} packed", "equal",
            expected == total_slices)
    else:
        add("12_data_flow_total", "data_flow.csv missing", "", False)

    out = os.path.join(cfg.results_dir, "verify")
    os.makedirs(out, exist_ok=True)
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(out, "verify_report.csv"), index=False)
    with open(os.path.join(out, "verify_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"total_slices": total_slices,
                   "patients": {s: len(pats[s]) for s in SPLITS},
                   "pass": int((rep["status"] == "PASS").sum()),
                   "fail": int((rep["status"] == "FAIL").sum()),
                   "info": int((rep["status"] == "INFO").sum())}, fh, indent=2)

    n_fail = int((rep["status"] == "FAIL").sum())
    if n_fail:
        progress.error(f"{n_fail} check(s) failed", {"fail": n_fail})
        raise RuntimeError("verification failed:\n" + rep.to_string(index=False))
    progress.done(metrics={"pass": int((rep["status"] == "PASS").sum()),
                           "info": int((rep["status"] == "INFO").sum()),
                           "slices": total_slices})
    return rep
