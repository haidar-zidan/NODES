"""SHA-256 checksums of the packed dataset.

A file can be damaged after the pipeline wrote it, and still have the right
size and open without an error: a block lost in a transfer simply reads back as
zeros. Shape and range checks do not notice that. The checksum list is written
by pack(), next to the files, in the format `sha256sum -c` reads, so a copy can
be checked anywhere without this package.
"""
import hashlib
import os

CHECKSUM_FILE = "SHA256SUMS"
SPLITS = ("train", "val", "test")
RELEASE_FILES = (["data_flow.csv", "split_patients.csv", "nodules.csv", "scans.csv",
                  "build_info.json"]
                 + [f"meta_{s}.csv" for s in SPLITS]
                 + [f"{k}_{s}.npy" for s in SPLITS for k in ("images", "masks", "bodies")])


def sha256_file(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(folder):
    """Hash every release file as it is on disk and write SHA256SUMS."""
    lines = [f"{sha256_file(os.path.join(folder, f))}  {f}\n" for f in RELEASE_FILES]
    path = os.path.join(folder, CHECKSUM_FILE)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(lines)
    return path


def check_checksums(folder):
    """Return the problems found, as 'name: reason', or None if there is no list."""
    path = os.path.join(folder, CHECKSUM_FILE)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        want = {name: digest for digest, name in (ln.split(maxsplit=1) for ln in
                                                  fh.read().splitlines() if ln.strip())}
    problems = [f"{f}: not listed" for f in RELEASE_FILES if f not in want]
    for name, digest in want.items():
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            problems.append(f"{name}: missing")
        elif sha256_file(p) != digest:
            problems.append(f"{name}: differs")
    return problems
