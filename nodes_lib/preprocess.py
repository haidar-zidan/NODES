"""Stage 1: preprocessing under explicit inclusion criteria.

Per scan (parallelisable):
  1. scan level  : slice thickness <= 2.5 mm
  2. nodule level: marked by >= 3 different readers, median diameter >= 3 mm,
                   median-high malignancy >= 3
  3. slice level : largest qualifying cross-section on the slice >= 7.07 mm^2
                   and no NON-qualifying annotated nodule on the slice
                   (otherwise a visible nodule would be labelled background)
  4. negative scans (no contour from any reader): 10 slices evenly spaced in
     the 30%-70% depth range. A slice that may show a nodule < 3 mm marked by
     any reader is replaced by the nearest slice that does not.
Masks: 50 % consensus with one vote per reader. Images: HU window [-1000, 400]
-> [0, 1], resized to 512 if needed.

Pack (single job): patient-level split 80/10/10, arrays, metadata, checksums.
"""
import glob
import hashlib
import json
import os
import statistics
import time
from collections import Counter

import numpy as np
import pandas as pd

from .checksums import RELEASE_FILES, SPLITS, write_checksums
from .compat import import_pylidc
from .dicom import find_slice, read_hu, read_series
from .download import series_dir
from .runinfo import environment, peak_memory_mb

STAT_KEYS = ["scans", "excluded_thickness", "clusters", "fail_readers",
             "fail_diameter", "fail_malignancy", "qualifying_nodules",
             "candidate_slices", "excluded_small_area", "excluded_nonqualifying_overlap",
             "positive_slices", "negative_scans", "negative_slices",
             "negative_slices_moved", "scans_without_output"]
SLICE_COLUMNS = ["slice_index", "slice_z_mm", "has_nodule", "n_nodules", "nodule_ids",
                 "nodule_area_mm2", "malignancy_max", "readers_min",
                 "small_nodule_marks", "non_nodule_marks", "pixel_spacing_mm",
                 "slice_thickness_mm", "slice_spacing_mm", "uniform_spacing",
                 "manufacturer"]
NODULE_COLUMNS = ["nodule_id", "slice_thickness_mm", "pixel_spacing_mm",
                  "n_annotations", "n_readers", "median_diameter_mm",
                  "malignancy_median_high", "first_slice", "last_slice",
                  "centre_row", "centre_column", "status"]


def scan_key(row):
    return f"{row['patient_id']}__{row['series_uid'][-12:]}"


def settings_of(cfg):
    """Every setting except the paths, which differ between machines."""
    return {k: v for k, v in cfg.as_dict().items() if k not in ("root", "raw_root", "split_file")}


def fingerprint(cfg):
    """Identifies the code and settings behind a per-scan file, so that files
    left by another version are redone instead of being mixed in."""
    settings = {k: v for k, v in settings_of(cfg).items()
                if not k.startswith(("tcia_", "download_"))}
    h = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for name in ("annotations.py", "dicom.py", "preprocess.py"):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), name), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ annotations
def find_nodules(cfg, scan, reader_of):
    """Every annotation cluster of a scan, with the first criterion it fails.

    Each reader counts once. One who drew the nodule in several pieces gives it
    the largest diameter and the highest rating of the pieces. `annotations`
    holds the pylidc objects; the other fields go to nodules.csv."""
    thick, out = scan.slice_thickness > cfg.max_slice_thickness_mm, []
    for i, cluster in enumerate(scan.cluster_annotations(verbose=False), 1):
        boxes = np.array([a.bbox_matrix() for a in cluster])
        centre = np.mean([a.centroid for a in cluster], axis=0)
        pieces = {}
        for a in cluster:
            pieces.setdefault(reader_of[a.id], []).append(a)
        diameter = statistics.median(max(a.diameter for a in p) for p in pieces.values())
        rating = statistics.median_high(max(a.malignancy for a in p) for p in pieces.values())
        n = {"nodule_id": i, "slice_thickness_mm": float(scan.slice_thickness),
             "pixel_spacing_mm": float(scan.pixel_spacing),
             "n_annotations": len(cluster),
             "n_readers": len(pieces), "median_diameter_mm": float(diameter),
             "malignancy_median_high": int(rating),
             "first_slice": int(boxes[:, 2, 0].min()), "last_slice": int(boxes[:, 2, 1].max()),
             "centre_row": round(float(centre[0]), 1), "centre_column": round(float(centre[1]), 1)}
        n["status"] = ("thick_scan" if thick
                       else "fail_readers" if n["n_readers"] < cfg.min_readers
                       else "fail_diameter" if n["median_diameter_mm"] < cfg.min_diameter_mm
                       else "fail_malignancy" if n["malignancy_median_high"] < cfg.min_malignancy
                       else "qualifying")
        n["annotations"] = cluster
        out.append(n)
    return out


def reader_masks(cluster, reader_of):
    """One mask per reader over the box that holds the whole cluster. A reader
    who drew the nodule in several pieces gets the union of the pieces, and so
    one vote. Returns ({reader: mask}, first row, first column, first slice)."""
    boxes = np.array([a.bbox_matrix() for a in cluster])
    box = np.c_[boxes[:, :, 0].min(0), boxes[:, :, 1].max(0)]
    masks = {}
    for a in cluster:
        m, r = a.boolean_mask(bbox=box), reader_of[a.id]
        masks[r] = masks[r] | m if r in masks else m
    return masks, [int(v) for v in box[:, 0]]


def consensus(masks, level):
    return np.mean(list(masks.values()), axis=0) >= level


def place(crops, shape):
    """Union of (mask, row, column) crops on an empty slice."""
    out = np.zeros(shape, dtype=bool)
    for m, r, c in crops:
        out[r:r + m.shape[0], c:c + m.shape[1]] |= m
    return out


def negative_slices(cfg, zvals, thickness, small_z):
    """Evenly spaced slices, without the ones that may show a marked nodule
    < 3 mm. Returns (slice numbers, how many had to move)."""
    n, (lo, hi) = len(zvals), cfg.negative_depth_range
    want = [int(k) for k in np.unique(np.linspace(lo * (n - 1), hi * (n - 1),
                                                  cfg.n_negative_slices).round())]
    free = [not near(zvals[k], small_z, cfg, thickness) for k in range(n)]
    keep = [k for k in want if free[k]]
    spare = {k for k in range(want[0], want[-1] + 1) if free[k]} - set(keep)
    for k in want:
        if not free[k] and spare:
            other = min(spare, key=lambda s: (abs(s - k), s))
            spare.remove(other)
            keep.append(other)
    return sorted(keep), sum(k not in want for k in keep)


def near(z, mark_z, cfg, thickness):
    """Number of point marks that a slice at z may show: a 3 mm nodule centred
    on the mark would reach into the thickness of the slice."""
    reach = (cfg.small_nodule_mm + thickness) / 2 + 1e-6
    return int(sum(abs(z - m) <= reach for m in mark_z))


def select(cfg, scan, marks, shape=(512, 512)):
    """Everything the annotations decide, without reading an image.

    Returns (stats, nodules, slices). Each slice is a dict of metadata plus
    `mask`, in the original pixel grid."""
    st = dict.fromkeys(STAT_KEYS, 0)
    st["scans"] = 1
    reader_of = {int(a): r for a, r in marks["reader"].items()}
    small_z = [m[1] for m in marks["small_nodules"]]
    other_z = [m[1] for m in marks["non_nodules"]]
    zvals, thick = scan.slice_zvals, float(scan.slice_thickness)
    px2 = float(scan.pixel_spacing) ** 2
    nodules, slices = find_nodules(cfg, scan, reader_of), []

    def add(k, mask, here):
        slices.append({
            "slice_index": int(k), "slice_z_mm": float(zvals[k]),
            "has_nodule": int(bool(here)), "n_nodules": len(here),
            "nodule_ids": ";".join(str(n["nodule_id"]) for n in here),
            "nodule_area_mm2": float(mask.sum() * px2),
            "malignancy_max": max((n["malignancy_median_high"] for n in here), default=0),
            "readers_min": min((n["n_readers"] for n in here), default=0),
            "small_nodule_marks": near(zvals[k], small_z, cfg, thick),
            "non_nodule_marks": near(zvals[k], other_z, cfg, thick), "mask": mask})

    if thick > cfg.max_slice_thickness_mm:
        st.update(excluded_thickness=1, scans_without_output=1)
        return st, nodules, slices
    st["clusters"] = len(nodules)
    for n in nodules:
        st["qualifying_nodules" if n["status"] == "qualifying" else n["status"]] += 1
    good = [n for n in nodules if n["status"] == "qualifying"]
    if good:
        blocked = {k for n in nodules if n["status"] != "qualifying"
                   for a in n["annotations"] for k in range(*a.bbox()[2].indices(len(zvals)))}
        crops = {}                          # slice -> [(nodule, area, crop), ...]
        for n in good:
            masks, (r, c, k0) = reader_masks(n["annotations"], reader_of)
            m = consensus(masks, cfg.consensus_level)
            for i in range(m.shape[2]):
                if m[:, :, i].any():
                    crops.setdefault(k0 + i, []).append(
                        (n, float(m[:, :, i].sum() * px2), (m[:, :, i], r, c)))
        st["candidate_slices"] = len(crops)
        for k in sorted(crops):
            if max(area for _, area, _ in crops[k]) < cfg.min_area_mm2:
                st["excluded_small_area"] += 1
            elif k in blocked:
                st["excluded_nonqualifying_overlap"] += 1
            else:
                add(k, place([crop for _, _, crop in crops[k]], shape),
                    [n for n, _, _ in crops[k]])
        st["positive_slices"] = len(slices)
    elif not nodules:
        keep, moved = negative_slices(cfg, zvals, thick, small_z)
        for k in keep:
            add(k, np.zeros(shape, dtype=bool), [])
        st.update(negative_scans=1, negative_slices=len(keep), negative_slices_moved=moved)
    st["scans_without_output"] = int(not slices)
    return st, nodules, slices


# ----------------------------------------------------------------------- images
def _window(hu, cfg):
    return np.clip((hu - cfg.hu_min) / (cfg.hu_max - cfg.hu_min), 0.0, 1.0)


def _body_mask(hu, cfg):
    """Patient body: HU above the soft-tissue threshold, largest connected
    component, holes filled."""
    from scipy import ndimage
    m = hu > cfg.body_threshold_hu
    m = ndimage.binary_closing(m, iterations=2)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.ones(hu.shape, dtype=bool)
    sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
    return ndimage.binary_fill_holes(lab == (int(np.argmax(sizes)) + 1))


def _resize(img, size, order):
    if img.shape == (size, size):
        return img
    from skimage.transform import resize
    return resize(img, (size, size), order=order, preserve_range=True,
                  anti_aliasing=False).astype(img.dtype)


def make_image(hu, cfg):
    return _resize(_window(hu, cfg).astype(np.float32), cfg.image_size, 1).astype(np.float16)


def process_scan(cfg, row, marks):
    """Write per_scan/<key>.npz and <key>.json. Returns the stats dict."""
    t0 = time.time()
    os.makedirs(cfg.per_scan_dir, exist_ok=True)
    key, code = scan_key(row), fingerprint(cfg)
    out = os.path.join(cfg.per_scan_dir, key)
    if os.path.exists(out + ".json"):
        with open(out + ".json", encoding="utf-8") as fh:
            old = json.load(fh)
        if old.get("fingerprint") == code:
            return old["stats"]

    pl, _ = import_pylidc()
    scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == row["series_uid"]).first()
    files, acq = read_series(series_dir(cfg, row), row["series_uid"])
    zvals = scan.slice_zvals
    acq["z_matches_annotations"] = int(
        len(files) == len(zvals) and np.allclose([z for z, _ in files], zvals, atol=0.01))
    shape = tuple(int(acq[k]) for k in ("rows", "columns"))
    st, nodules, slices = select(cfg, scan, marks, shape)

    images, masks, bodies = [], [], []
    for s in slices:
        hu = read_hu(find_slice(files, s["slice_z_mm"]))
        images.append(make_image(hu, cfg))
        masks.append(_resize(s.pop("mask").astype(np.uint8), cfg.image_size, 0))
        bodies.append(_resize(_body_mask(hu, cfg).astype(np.uint8), cfg.image_size, 0))
        s.update(pixel_spacing_mm=float(scan.pixel_spacing) * shape[0] / cfg.image_size,
                 slice_thickness_mm=float(scan.slice_thickness),
                 slice_spacing_mm=float(scan.slice_spacing),
                 uniform_spacing=acq["uniform_spacing"], manufacturer=acq["manufacturer"])
    if slices:
        np.savez(out + ".npz", images=np.stack(images), masks=np.stack(masks),
                 bodies=np.stack(bodies))
    status = ("thick_slices" if st["excluded_thickness"] else
              "nodule" if st["positive_slices"] else "negative" if st["negative_slices"] else
              "no_qualifying_nodule" if not st["qualifying_nodules"] else "no_qualifying_slice")
    record = {"key": key, "fingerprint": code, "patient_id": row["patient_id"],
              "series_uid": row["series_uid"], "stats": st, "slices": slices,
              "nodules": [{k: n[k] for k in NODULE_COLUMNS} for n in nodules],
              "scan": {"status": status, "n_files_expected": row["image_count"], **acq,
                       "pixel_spacing_mm": float(scan.pixel_spacing),
                       "slice_thickness_mm": float(scan.slice_thickness),
                       "slice_spacing_mm": float(scan.slice_spacing),
                       "reading_sessions": marks["sessions"], "nodules": len(nodules),
                       "small_nodule_marks": len(marks["small_nodules"]),
                       "non_nodule_marks": len(marks["non_nodules"]),
                       "slices_released": len(slices)},
              "seconds": round(time.time() - t0, 2), "peak_memory_mb": peak_memory_mb()}
    with open(out + ".json.part", "w", encoding="utf-8") as fh:
        json.dump(record, fh)
    os.replace(out + ".json.part", out + ".json")
    return st


def process_rows(cfg, rows, index, progress):
    """Process a list of series. A scan that fails does not stop the others: it
    is reported under `failed`, and the caller must not pack before it is solved."""
    progress.start("preprocess", len(rows))
    agg, failed = dict.fromkeys(STAT_KEYS, 0), []
    for row in rows:
        try:
            st = process_scan(cfg, row, index[row["series_uid"]])
        except Exception as exc:
            failed.append(f"{row['patient_id']}: {exc!r}")
            progress.error(failed[-1])
            continue
        for k in STAT_KEYS:
            agg[k] += st[k]
        progress.update(1, row["patient_id"],
                        {"pos": st["positive_slices"], "neg": st["negative_slices"],
                         "qual": st["qualifying_nodules"]})
    progress.done(metrics={k: agg[k] for k in ("positive_slices", "negative_slices",
                                                "qualifying_nodules")})
    return {**agg, "failed": failed}


# ------------------------------------------------------------------------- pack
def _draw_split(patients, fractions, rng):
    patients = sorted(patients)
    rng.shuffle(patients)
    n = len(patients)
    if n == 0:
        return [], [], []
    n_val = max(1, round(fractions[1] * n)) if n >= 3 else 0
    n_test = max(1, round(fractions[2] * n)) if n >= 3 else 0
    n_train = n - n_val - n_test
    return (patients[:n_train], patients[n_train:n_train + n_val],
            patients[n_train + n_val:])


def read_split(cfg):
    table = pd.read_csv(cfg.split_file)
    return dict(zip(table["patient_id"], table["split"]))


def assign_split(cfg, with_nodule, negative):
    """{patient: subset}, for patients who contribute slices."""
    patients = with_nodule | negative
    if cfg.split_file:
        split = read_split(cfg)
        new = sorted(patients - set(split))
        if new:
            raise RuntimeError(f"{len(new)} patient(s) are not in {cfg.split_file}, "
                               f"e.g. {new[:5]}. Other criteria need a new split: "
                               "set split_file to ''")
        return {p: split[p] for p in patients}
    rng, split = np.random.default_rng(cfg.seed), {}
    for group in (with_nodule, negative):       # each stratum on its own
        for name, members in zip(SPLITS, _draw_split(group, cfg.split_fractions, rng)):
            split.update(dict.fromkeys(members, name))
    return split


def read_records(folder):
    recs = []
    for p in sorted(glob.glob(os.path.join(folder, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            recs.append(json.load(fh))
    return recs


def pack(cfg, progress, commit="unknown"):
    """Aggregate the per-scan outputs: arrays per subset, metadata tables, and a
    checksum of every file written."""
    t0 = time.time()
    progress.start("pack_scan", 0)
    recs = read_records(cfg.per_scan_dir)
    stale = [r["key"] for r in recs if r.get("fingerprint") != fingerprint(cfg)]
    if stale:
        raise RuntimeError(f"{len(stale)} scan(s) were made by other code or settings, "
                           f"e.g. {stale[:3]}; run the preprocess stage again")

    def out(name):
        return os.path.join(cfg.processed_dir, name)

    def ids(r):
        return {"patient_id": r["patient_id"], "series_uid": r["series_uid"]}

    def subset(r):
        return split[r["patient_id"]] if r["slices"] else ""

    agg = {k: sum(r["stats"][k] for r in recs) for k in STAT_KEYS}
    pd.DataFrame([{"criterion": k, "count": v} for k, v in agg.items()]).to_csv(
        out("data_flow.csv"), index=False)
    progress.info("data flow written", agg)

    with_nodule = {r["patient_id"] for r in recs if r["stats"]["positive_slices"]}
    negative = {r["patient_id"] for r in recs if r["slices"]} - with_nodule
    split = assign_split(cfg, with_nodule, negative)
    pd.DataFrame([{"patient_id": p, "split": s, "has_nodule_patient": int(p in with_nodule)}
                  for p, s in sorted(split.items())]).to_csv(out("split_patients.csv"), index=False)
    pd.DataFrame([{**ids(r), "split": subset(r), **r["scan"]} for r in recs]).to_csv(
        out("scans.csv"), index=False)
    released = Counter((r["key"], i) for r in recs for s in r["slices"]
                       for i in s["nodule_ids"].split(";"))
    pd.DataFrame([{**ids(r), **n, "slices_released": released[r["key"], str(n["nodule_id"])]}
                  for r in recs for n in r["nodules"]],
                 columns=["patient_id", "series_uid", *NODULE_COLUMNS, "slices_released"]
                 ).to_csv(out("nodules.csv"), index=False)

    size = cfg.image_size
    for name in SPLITS:
        members = [r for r in recs if subset(r) == name]
        n = sum(len(r["slices"]) for r in members)
        progress.start(f"pack_{name}", n)
        arrays = {k: np.lib.format.open_memmap(out(f"{k}_{name}.npy"), mode="w+", dtype=t,
                                               shape=(n, size, size))
                  for k, t in (("images", np.float16), ("masks", np.uint8), ("bodies", np.uint8))}
        rows, i = [], 0
        for r in members:
            m = len(r["slices"])
            with np.load(os.path.join(cfg.per_scan_dir, r["key"] + ".npz")) as z:
                for k, a in arrays.items():
                    a[i:i + m] = z[k]
            rows += [{"index": i + j, **ids(r), **s} for j, s in enumerate(r["slices"])]
            i += m
            progress.update(m, r["patient_id"])
        for a in arrays.values():
            a.flush()
        del arrays, a
        meta = pd.DataFrame(rows, columns=["index", "patient_id", "series_uid", *SLICE_COLUMNS])
        meta.to_csv(out(f"meta_{name}.csv"), index=False)
        progress.done(metrics={"slices": n, "patients": len({r["patient_id"] for r in members}),
                               "nodule_slices": int(meta["has_nodule"].sum())})

    sec = [r["seconds"] for r in recs]
    with open(out("build_info.json"), "w", encoding="utf-8") as fh:
        json.dump({"commit": commit, "fingerprint": fingerprint(cfg),
                   "settings": settings_of(cfg), "scans": len(recs),
                   "scan_seconds_total": round(sum(sec), 1),
                   "scan_seconds_median": statistics.median(sec) if sec else 0,
                   "scan_seconds_max": max(sec, default=0),
                   "scan_peak_memory_mb": max((r["peak_memory_mb"] for r in recs), default=0),
                   "pack_seconds": round(time.time() - t0, 1), **environment()}, fh, indent=2)
    progress.start("pack_checksums", len(RELEASE_FILES))
    write_checksums(cfg.processed_dir)
    progress.done("SHA256SUMS written")
    return agg
