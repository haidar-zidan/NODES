"""Single source of truth for every setting used by the pipeline.

Change a value here, not inside a stage module, so the documentation and the
code cannot drift apart. Every value that affects which data is kept is listed
under "inclusion criteria" and is reported in data_flow.csv.
"""
import dataclasses
import math
import os
from dataclasses import dataclass

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


@dataclass
class Config:
    # ------------------------------------------------------------------ paths
    root: str = "/vol"                           # everything the pipeline writes
    raw_root: str = ""                           # holds raw/LIDC-IDRI; "" = root

    # --------------------------------------------------------------- download
    tcia_base: str = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
    tcia_collection: str = "LIDC-IDRI"
    download_retries: int = 4
    download_timeout_s: int = 600
    # Original annotation files. pylidc leaves out who drew each contour and
    # every mark without a contour, so both are read from here.
    xml_url: str = ("https://www.cancerimagingarchive.net/wp-content/uploads/"
                    "LIDC-XML-only.zip")
    xml_sha256: str = "644557a3aa305602609c718b0cae33a93be762e8901a80bcd9df735b0ec6ab90"

    # ---------------------------------------------------- inclusion criteria
    # As in LUNA16:
    max_slice_thickness_mm: float = 2.5          # scan level
    min_readers: int = 3                         # nodule level, different readers
    min_diameter_mm: float = 3.0                 # nodule level, median
    # Added here, not part of LUNA16:
    min_malignancy: int = 3                      # nodule level, median-high
    min_area_mm2: float = math.pi * 1.5 ** 2     # slice level, circle of 3 mm

    consensus_level: float = 0.5                 # share of readers, one vote each

    # ----------------------------------------------------------- image making
    hu_min: float = -1000.0
    hu_max: float = 400.0
    image_size: int = 512
    # Body mask, stored per slice: HU above this, largest connected component,
    # holes filled. Not used to alter the image, only as a region of interest.
    body_threshold_hu: float = -500.0

    # ------------------- negative slices, from scans without a nodule contour
    n_negative_slices: int = 10
    negative_depth_range: tuple = (0.3, 0.7)     # fraction of scan depth
    # A nodule below this size is marked by one point only. A slice may show it
    # when the slice lies within half this size of the point.
    small_nodule_mm: float = 3.0

    # ------------------------------------------------------------------ split
    split_fractions: tuple = (0.8, 0.1, 0.1)     # of PATIENTS, not slices
    seed: int = 42
    # Published assignment, drawn once with the two settings above and reused,
    # so a patient never changes subset between versions. "" draws a new split.
    split_file: str = os.path.join(DATA_DIR, "split_patients.csv")

    # --------------------------------------------------------- derived paths
    @property
    def raw_dir(self):
        return os.path.join(self.raw_root or self.root, "raw", "LIDC-IDRI")

    @property
    def annotations_dir(self):
        return os.path.join(self.root, "annotations")

    @property
    def processed_dir(self):
        return os.path.join(self.root, "processed")

    @property
    def per_scan_dir(self):
        return os.path.join(self.processed_dir, "per_scan")

    @property
    def evaluation_dir(self):
        return os.path.join(self.root, "evaluation")

    @property
    def results_dir(self):
        return os.path.join(self.root, "results")

    @property
    def logs_dir(self):
        return os.path.join(self.root, "logs")

    def replace(self, **kw):
        return dataclasses.replace(self, **kw)

    def as_dict(self):
        return dataclasses.asdict(self)
