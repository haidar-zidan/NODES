"""What pylidc leaves out of the LIDC-IDRI annotations.

The original XML files hold one reading session per radiologist, normally four.
A session lists three kinds of finding:

    nodule >= 3 mm       contours and ratings
    nodule <  3 mm       one point, no contour
    non-nodule >= 3 mm   one point, no contour

pylidc stores the first kind, but not which session it came from, so two
contours of one nodule can belong to the same reader without anyone noticing.
It does not store the other two kinds at all, so a scan without contours looks
free of nodules when it is not. This module recovers both from the XML files.
"""
import json
import os
import xml.etree.ElementTree as ET
import zipfile

from .checksums import sha256_file
from .compat import import_pylidc

INDEX_FILE = "index.json"


def fetch_xml(cfg):
    """Path of the annotation archive, downloaded once and checked every time."""
    path = os.path.join(cfg.annotations_dir, os.path.basename(cfg.xml_url))
    if not os.path.exists(path):
        import requests
        os.makedirs(cfg.annotations_dir, exist_ok=True)
        r = requests.get(cfg.xml_url, timeout=cfg.download_timeout_s)
        r.raise_for_status()
        with open(path + ".part", "wb") as fh:
            fh.write(r.content)
        os.replace(path + ".part", path)
    if sha256_file(path) != cfg.xml_sha256:
        raise RuntimeError(f"{path} is not the annotation archive this pipeline "
                           "was written for: its SHA-256 differs")
    return path


def _tag(node):
    return node.tag.rsplit("}", 1)[-1]


def _first(node, *names):
    """Text of the first descendant with one of these tag names."""
    return next(e.text.strip() for e in node.iter() if _tag(e) in names and e.text)


def _point(node):
    return int(_first(node, "xCoord")), int(_first(node, "yCoord"))


def read_xml(path):
    """{series uid: [reading file, ...]} for every CT reading in the archive."""
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in sorted(n for n in zf.namelist() if n.lower().endswith(".xml")):
            root = ET.fromstring(zf.read(name))
            if _tag(root) != "LidcReadMessage":      # chest X-ray readings
                continue
            sessions = [e for e in root if _tag(e) == "readingSession"]
            rec = {"xml": name, "sessions": len(sessions), "contours": [],
                   "small_nodules": [], "non_nodules": []}
            for reader, session in enumerate(sessions):
                for e in session:
                    if _tag(e) == "nonNodule":
                        rec["non_nodules"].append(
                            [reader, float(_first(e, "imageZposition")), *_point(e)])
                    elif _tag(e) == "unblindedReadNodule":
                        rois = [(float(_first(q, "imageZposition")),
                                 tuple(_point(p) for p in q if _tag(p) == "edgeMap"))
                                for q in e if _tag(q) == "roi"]
                        rated = any(_tag(c) == "characteristics" and len(c) for c in e)
                        if rated or sum(len(p) for _, p in rois) > 1:
                            rec["contours"].append(
                                (reader, {(round(z, 2), p) for z, p in rois}))
                        elif rois:
                            z, points = rois[0]
                            rec["small_nodules"].append([reader, z, *points[0]])
            uid = _first(root, "SeriesInstanceUid", "CTSeriesInstanceUid")
            out.setdefault(uid, []).append(rec)
    return out


def match_readers(annotations, files):
    """Find the reading session of every pylidc annotation of one series.

    annotations: {annotation id: set of (z, points)}. A few series have several
    reading files; the one that explains the most annotations is used, and its
    marks with it. Returns (file, {annotation id: session number})."""
    best, best_map = files[0], {}
    for rec in files:
        used, found = set(), {}
        for a, contours in annotations.items():
            n, j = max(((len(contours & c), j) for j, (_, c) in enumerate(rec["contours"])
                        if j not in used), default=(0, None))
            if n:
                used.add(j)
                found[a] = rec["contours"][j][0]
        if len(found) > len(best_map):
            best, best_map = rec, found
    return best, best_map


def build_index(cfg, progress):
    """Write annotations/index.json: per series, the session behind every pylidc
    annotation and every mark that has no contour."""
    pl, _ = import_pylidc()
    progress.start("annotation_index", 2, "reading the XML files")
    files = read_xml(fetch_xml(cfg))
    progress.update(1, f"{len(files)} CT series with a reading file")
    uid_of = dict(pl.query(pl.Scan.id, pl.Scan.series_instance_uid).all())
    annotations = {uid: {} for uid in uid_of.values()}
    owner = {}
    for a, scan_id in pl.query(pl.Annotation.id, pl.Annotation.scan_id).all():
        owner[a] = annotations[uid_of[scan_id]].setdefault(a, set())
    for a, z, coords in pl.query(pl.Contour.annotation_id, pl.Contour.image_z_position,
                                 pl.Contour.coords).all():
        owner[a].add((round(z, 2), tuple(tuple(map(int, p.split(",")))
                                         for p in coords.split("\n") if p)))
    index, unmatched = {}, []
    for uid, anns in annotations.items():
        rec, reader = match_readers(anns, files[uid])
        unmatched += [a for a in anns if a not in reader]
        index[uid] = {"xml": rec["xml"], "sessions": rec["sessions"],
                      "reader": {str(a): r for a, r in sorted(reader.items())},
                      "small_nodules": rec["small_nodules"],
                      "non_nodules": rec["non_nodules"]}
    if unmatched:
        raise RuntimeError(f"no reading session found for annotations {unmatched[:20]}")
    path = os.path.join(cfg.annotations_dir, INDEX_FILE)
    with open(path + ".part", "w", encoding="utf-8") as fh:
        json.dump(index, fh)
    os.replace(path + ".part", path)
    progress.update(1, f"index written: {path}",
                    {"series": len(index), "annotations": len(owner)})
    progress.done()
    return path


def read_index(cfg):
    with open(os.path.join(cfg.annotations_dir, INDEX_FILE), encoding="utf-8") as fh:
        return json.load(fh)
