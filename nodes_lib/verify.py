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
   9 masks match metadata     slices marked has_nodule = 0 have empty masks,
                              slices marked 1 do not, and the mask area equals
                              the area recorded for the slice
  10 body mask sane           the body mask covers a plausible fraction, is
                              never empty, and contains the nodule mask
  11 physical spacing present pixel spacing and slice spacing are positive
  12 data flow adds up        data_flow.csv totals match the packed slices
  13 checksums match          every file still has the SHA-256 that pack() wrote

Checks 6, 7, 9 and 10 read EVERY slice. They used to sample the first few
hundred, which let empty masks further down the file pass.
"""
import json
import os

import numpy as np
import pandas as pd

from .checksums import CHECKSUM_FILE, SPLITS, check_checksums

TOL = 1e-6
CHUNK = 32                # slices read at a time, so memory stays flat
NATIVE_SIZE = 512         # in-plane size of every LIDC-IDRI scan
AREA_RTOL = 0.01          # mask area against metadata, when nothing was resized


def _load(cfg, split):
    d = cfg.processed_dir
    return (np.load(os.path.join(d, f"images_{split}.npy"), mmap_mode="r"),
            np.load(os.path.join(d, f"masks_{split}.npy"), mmap_mode="r"),
            np.load(os.path.join(d, f"bodies_{split}.npy"), mmap_mode="r"),
            pd.read_csv(os.path.join(d, f"meta_{split}.csv")))


def _scan(img, msk, bod):
    """Per-slice figures for every slice of one split."""
    n = min(len(img), len(msk), len(bod))
    f = {k: np.zeros(n) for k in ("lo", "hi", "mask_max", "body_max",
                                  "mask_px", "body_px", "outside_px")}
    for a in range(0, n, CHUNK):
        s = slice(a, min(a + CHUNK, n))
        x, m, b = (np.asarray(v[s]).reshape(s.stop - a, -1) for v in (img, msk, bod))
        f["lo"][s], f["hi"][s] = x.min(1), x.max(1)
        f["mask_max"][s], f["body_max"][s] = m.max(1), b.max(1)
        f["mask_px"][s], f["body_px"][s] = np.count_nonzero(m, 1), np.count_nonzero(b, 1)
        f["outside_px"][s] = np.count_nonzero((m > 0) & (b == 0), 1)
    return f


def _where(bad):
    """Note naming the first offending slices, so they can be looked up."""
    idx = np.flatnonzero(bad)
    return ("slices " + ",".join(map(str, idx[:20])) + (",..." if len(idx) > 20 else "")
            if len(idx) else "")


def run_verification(cfg, progress):
    rows = []

    def add(check, value, threshold, ok, note=""):
        rows.append({"check": check, "value": value, "threshold": threshold,
                     "status": "PASS" if ok else ("INFO" if ok is None else "FAIL"),
                     "note": note})
        progress.update(1, f"{check}: {rows[-1]['status']}", {"value": value})

    progress.start("verify", 5 + 13 * len(SPLITS))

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
        if not shapes_ok or len(meta) != n:
            add(f"3_metadata_rows_{s}", f"{len(meta)} vs {n}", "equal, index 0..n-1",
                len(meta) == n, "remaining checks of this split skipped")
            continue
        px = _scan(img, msk, bod)

        # --- 3 metadata rows
        idx_ok = (len(meta) == n
                  and meta["index"].tolist() == list(range(n)))
        add(f"3_metadata_rows_{s}", f"{len(meta)} vs {n}", "equal, index 0..n-1", idx_ok)

        # --- 6 image range
        lo, hi = float(px["lo"].min()), float(px["hi"].max())
        add(f"6_image_range_{s}", f"[{lo:.4f}, {hi:.4f}]", "[0, 1]",
            lo >= -TOL and hi <= 1 + TOL)

        # --- 7 binary masks
        mv, bv = int(px["mask_max"].max()), int(px["body_max"].max())
        add(f"7_mask_values_{s}", f"max masks={mv} bodies={bv}", "<= 1",
            mv <= 1 and bv <= 1)

        nod = meta["has_nodule"] == 1
        # --- 8 inclusion criteria
        if nod.any():
            worst = float(meta.loc[nod, "nodule_area_mm2"].min())
            add(f"8_min_nodule_area_{s}", round(worst, 4), round(cfg.min_area_mm2, 4),
                worst >= cfg.min_area_mm2 - 1e-3, "mm^2, slice-level criterion")
        else:
            add(f"8_min_nodule_area_{s}", "no nodule slices", "", None)

        # --- 9 masks agree with the metadata, both ways
        pos = nod.to_numpy()
        bad = ~pos & (px["mask_px"] > 0)
        add(f"9a_clean_slices_with_mask_{s}", int(bad.sum()), 0, not bad.any(), _where(bad))
        bad = pos & (px["mask_px"] == 0)
        add(f"9b_nodule_slices_without_mask_{s}", int(bad.sum()), 0, not bad.any(),
            _where(bad))
        want = meta["nodule_area_mm2"].to_numpy()
        area = px["mask_px"] * meta["pixel_spacing_mm"].to_numpy() ** 2
        bad = pos & (np.abs(area - want) > AREA_RTOL * want)
        # Nearest-neighbour resizing changes small areas, so this only judges
        # masks that were stored at the native size.
        add(f"9c_mask_area_mismatch_{s}", int(bad.sum()), 0,
            not bad.any() if cfg.image_size == NATIVE_SIZE else None, _where(bad))

        # --- 10 body mask
        frac = float(px["body_px"].mean() / cfg.image_size ** 2)
        add(f"10a_body_mask_fraction_{s}", round(frac, 4), "0.10 - 0.95",
            0.10 <= frac <= 0.95, "mean over all slices")
        bad = px["outside_px"] > 0
        add(f"10b_nodule_outside_body_{s}", int(bad.sum()), 0, not bad.any(), _where(bad))
        bad = px["body_px"] == 0
        add(f"10c_empty_body_masks_{s}", int(bad.sum()), 0, not bad.any(), _where(bad))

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

    # --- 13 checksums
    problems = check_checksums(cfg.processed_dir)
    if problems is None:
        add("13_checksum_problems", f"no {CHECKSUM_FILE}", "", None,
            "packed before checksums were recorded")
    else:
        add("13_checksum_problems", len(problems), 0, not problems, ";".join(problems))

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
