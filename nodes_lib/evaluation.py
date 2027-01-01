"""Optional stage: images for testing beyond the inclusion criteria.

The release holds only slices that pass every criterion, so it cannot show how a
trained model behaves on what the criteria leave out. This stage writes every
slice on which any reader drew a nodule, for every patient who is not in the
training or validation subset: the test patients and the patients who are not in
the release. Nothing here is part of the release.

    evaluation/images.npy          float16, (n, 512, 512), windowed as the release
    evaluation/slices.csv          one row per image
    evaluation/nodule_slices.csv   one row per nodule on a slice
    evaluation/reader_masks.npy    uint8, one crop after another; bit r is set
                                   where reader r includes the pixel

`offset`, `height` and `width` in nodule_slices.csv cut a crop out of
reader_masks.npy, and `row` and `column` place it on the slice. Any consensus
level and any single reader can be rebuilt from it.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from .compat import import_pylidc
from .dicom import find_slice, read_hu, read_series
from .download import series_dir
from .preprocess import (consensus, find_nodules, fingerprint, make_image, reader_masks,
                         scan_key)

PER_NODULE = ["nodule_id", "status", "n_readers", "median_diameter_mm", "malignancy_median_high"]


def _split(cfg):
    table = pd.read_csv(os.path.join(cfg.processed_dir, "split_patients.csv"))
    return dict(zip(table["patient_id"], table["split"]))


def evaluation_rows(cfg, rows):
    """Annotated series of every patient whom no model sees in training. Needs the
    split that the preprocess stage wrote."""
    split = _split(cfg)
    return [r for r in rows if r["n_annotations"]
            and split.get(r["patient_id"]) not in ("train", "val")]


def _folder(cfg):
    return os.path.join(cfg.evaluation_dir, "per_scan")


def process_scan(cfg, row, marks):
    """Write evaluation/per_scan/<key>.npz and <key>.json. Returns the slice count."""
    t0 = time.time()
    os.makedirs(_folder(cfg), exist_ok=True)
    out, code = os.path.join(_folder(cfg), scan_key(row)), fingerprint(cfg)
    if os.path.exists(out + ".json"):
        with open(out + ".json", encoding="utf-8") as fh:
            old = json.load(fh)
        if old.get("fingerprint") == code:
            return len(old["slices"])
    pl, _ = import_pylidc()
    scan = pl.query(pl.Scan).filter(pl.Scan.series_instance_uid == row["series_uid"]).first()
    reader_of = {int(a): r for a, r in marks["reader"].items()}
    px, crops = float(scan.pixel_spacing), {}
    for n in find_nodules(cfg, scan, reader_of):
        masks, (r, c, k0) = reader_masks(n["annotations"], reader_of)
        bits = np.zeros(next(iter(masks.values())).shape, dtype=np.uint8)
        for reader, m in masks.items():
            bits[m] |= 1 << reader
        agreed = consensus(masks, cfg.consensus_level)
        for i in range(bits.shape[2]):
            if bits[:, :, i].any():
                crops.setdefault(k0 + i, []).append((
                    {**{k: n[k] for k in PER_NODULE}, "row": r, "column": c,
                     "height": bits.shape[0], "width": bits.shape[1],
                     "area_mm2": float(agreed[:, :, i].sum() * px ** 2)}, bits[:, :, i]))
    files, _ = read_series(series_dir(cfg, row), row["series_uid"])
    zvals, images, slices, nodules, flat = scan.slice_zvals, [], [], [], []
    for k in sorted(crops):
        images.append(make_image(read_hu(find_slice(files, float(zvals[k]))), cfg))
        nodules += [{"slice": len(slices), **n} for n, _ in crops[k]]
        flat += [b.ravel() for _, b in crops[k]]
        slices.append({"slice_index": int(k), "slice_z_mm": float(zvals[k]),
                       "pixel_spacing_mm": px, "slice_thickness_mm": float(scan.slice_thickness),
                       "slice_spacing_mm": float(scan.slice_spacing)})
    if slices:
        np.savez(out + ".npz", images=np.stack(images), reader_masks=np.concatenate(flat))
    with open(out + ".json.part", "w", encoding="utf-8") as fh:
        json.dump({"key": scan_key(row), "fingerprint": code, "patient_id": row["patient_id"],
                   "series_uid": row["series_uid"], "slices": slices, "nodules": nodules,
                   "seconds": round(time.time() - t0, 2)}, fh)
    os.replace(out + ".json.part", out + ".json")
    return len(slices)


def process_rows(cfg, rows, index, progress):
    """Process a list of series; see preprocess.process_rows about `failed`."""
    progress.start("evaluation", len(rows))
    n, failed = 0, []
    for row in rows:
        try:
            k = process_scan(cfg, row, index[row["series_uid"]])
        except Exception as exc:
            failed.append(f"{row['patient_id']}: {exc!r}")
            progress.error(failed[-1])
            continue
        n += k
        progress.update(1, row["patient_id"], {"slices": k})
    progress.done(metrics={"slices": n})
    return {"slices": n, "failed": failed}


def pack(cfg, progress):
    """Join the per-scan files and check them against the release."""
    recs = []
    for p in sorted(glob.glob(os.path.join(_folder(cfg), "*.json"))):
        with open(p, encoding="utf-8") as fh:
            recs.append(json.load(fh))
    if any(r["fingerprint"] != fingerprint(cfg) for r in recs):
        raise RuntimeError("some scans were made by other code or settings; "
                           "run the evaluation stage again")

    def out(name):
        return os.path.join(cfg.evaluation_dir, name)

    split = _split(cfg)
    test = pd.read_csv(os.path.join(cfg.processed_dir, "meta_test.csv"))
    at = {(u, k): i for i, u, k in zip(test["index"], test["series_uid"], test["slice_index"])}
    released = np.load(os.path.join(cfg.processed_dir, "images_test.npy"), mmap_mode="r")
    n, size = sum(len(r["slices"]) for r in recs), cfg.image_size
    progress.start("evaluation_pack", n)
    images = np.lib.format.open_memmap(out("images.npy"), mode="w+", dtype=np.float16,
                                       shape=(n, size, size))
    slices, nodules, flat, i, offset, compared = [], [], [], 0, 0, 0
    for r in recs:
        if not r["slices"]:
            continue
        with np.load(os.path.join(_folder(cfg), r["key"] + ".npz")) as z:
            x, bits = z["images"], z["reader_masks"]
        images[i:i + len(x)] = x
        for j, s in enumerate(r["slices"]):
            row = at.get((r["series_uid"], s["slice_index"]))
            if row is not None:
                compared += 1
                if not np.array_equal(released[row], x[j]):
                    raise RuntimeError(f"{r['key']} slice {s['slice_index']} differs "
                                       "from the release")
            slices.append({"index": i + j, "patient_id": r["patient_id"],
                           "series_uid": r["series_uid"],
                           "test_patient": int(split.get(r["patient_id"]) == "test"),
                           "in_release": int(row is not None), **s})
        for m in r["nodules"]:
            nodules.append({"index": i + m.pop("slice"), "series_uid": r["series_uid"],
                            **m, "offset": offset})
            offset += m["height"] * m["width"]
        flat.append(bits)
        i += len(x)
        progress.update(len(x), r["patient_id"])
    images.flush()
    flat = np.concatenate(flat)
    nodule_slices = int((test["has_nodule"] == 1).sum())
    if len(flat) != offset or compared != nodule_slices:
        raise RuntimeError(f"{len(flat)} mask pixels for {offset}, and {compared} of the "
                           f"{nodule_slices} released nodule slices found")
    np.save(out("reader_masks.npy"), flat)
    pd.DataFrame(slices).to_csv(out("slices.csv"), index=False)
    pd.DataFrame(nodules).to_csv(out("nodule_slices.csv"), index=False)
    res = {"slices": n, "nodule_slices": len(nodules),
           "patients": len({s["patient_id"] for s in slices}),
           "identical_to_release": compared}
    progress.done(metrics=res)
    return res
