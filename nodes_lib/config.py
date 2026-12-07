"""Single source of truth for every setting used by the pipeline.

Change a value here, not inside a stage module, so the documentation and the
code cannot drift apart. Every value that affects which data is kept is listed
under "inclusion criteria" and is reported in data_flow.csv.
"""
import dataclasses
import math
import os
from dataclasses import dataclass


@dataclass
class Config:
    # ------------------------------------------------------------------ paths
    root: str = "/vol"

    # --------------------------------------------------------------- download
    tcia_base: str = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
    tcia_collection: str = "LIDC-IDRI"
    download_retries: int = 4
    download_timeout_s: int = 600

    # ------------------------------------- inclusion criteria, LUNA16-derived
    max_slice_thickness_mm: float = 2.5          # scan level
    min_readers: int = 3                         # nodule level, of four
    min_diameter_mm: float = 3.0                 # nodule level, median
    min_malignancy: int = 3                      # nodule level, median-high
    min_area_mm2: float = math.pi * 1.5 ** 2     # slice level, circle of 3 mm
    consensus_level: float = 0.5                 # 50 % consensus contour

    # ----------------------------------------------------------- image making
    hu_min: float = -1000.0
    hu_max: float = 400.0
    image_size: int = 512
    # Lung-field masking is OFF. It sets most pixels to exactly zero, which
    # distorts any later analysis of added perturbations, and the LIDC-IDRI
    # source does not require it.
    lung_mask: bool = False
    lung_air_threshold_hu: float = -320.0
    # Body mask, stored per slice: HU above this, largest connected component,
    # holes filled. Not used to alter the image, only as a region of interest.
    body_threshold_hu: float = -500.0

    # --------------------------------------------- slices without annotations
    n_clean_slices: int = 10
    clean_depth_range: tuple = (0.3, 0.7)        # fraction of scan depth

    # ------------------------------------------------------------------ split
    split_fractions: tuple = (0.8, 0.1, 0.1)     # of PATIENTS, not slices
    seed: int = 42

    # --------------------------------------------------------- derived paths
    @property
    def raw_dir(self):
        return os.path.join(self.root, "raw", "LIDC-IDRI")

    @property
    def processed_dir(self):
        return os.path.join(self.root, "processed")

    @property
    def per_scan_dir(self):
        return os.path.join(self.processed_dir, "per_scan")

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
