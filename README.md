# NODES

A reproducible preprocessing pipeline that turns the raw **LIDC-IDRI** chest CT
collection into a curated, standardised lung-nodule segmentation dataset.

Three stages run on [Modal](https://modal.com): download the CT series from
TCIA, preprocess them under explicit inclusion criteria, and verify the packed
result. No stage needs a GPU or a deep-learning framework — the pipeline
produces data, it does not train on it.

---

## Why this exists

LIDC-IDRI ships the annotations of four radiologists per scan and no canonical
inclusion rule. Published work therefore applies different criteria, which makes
results hard to compare. In this collection, requiring agreement from at least
three of four readers alone removes **1,101 of 2,291** clustered nodules, so the
choice of criterion is not a detail.

NODES fixes one explicit, citable criterion, applies it reproducibly, and
reports how many scans, nodules and slices survive each step.

What it adds over the raw source:

- inclusion criteria stated explicitly and applied identically to every scan
- ready-to-use binary masks at 512 × 512 from the 50 % consensus of the readers,
  one vote per reader
- a table of **every** annotated nodule and every scan, with the criterion that
  removed it, so the effect of each choice can be checked
- a **body mask per slice**, which neither LIDC-IDRI nor LUNA16 provides
- a stratified patient-level split that can be reproduced exactly
- per-slice metadata carrying pixel and slice spacing in millimetres, so
  distance-based metrics can be computed in physical units

---

## Quick start

Ubuntu 24.04 marks the system Python as externally managed (PEP 668), so
`pip install` fails system-wide. Use a virtual environment.

```bash
git clone https://github.com/haidar-zidan/NODES.git
cd NODES

python3 -m venv .venv
.venv/bin/pip install modal
source .venv/bin/activate

modal setup          # or: export MODAL_TOKEN_ID / MODAL_TOKEN_SECRET
```

Then run the stages in order:

```bash
modal run modal_app.py --stage download      # 1,018 CT series, ~128 GB, 8 containers
modal run modal_app.py --stage probe         # the whole chain on 21 scans, a few minutes
modal run modal_app.py --stage preprocess    # inclusion criteria + patient split
modal run modal_app.py --stage verify        # must report 0 FAIL
```

Several stages at once, or the three that make the dataset:

```bash
modal run modal_app.py --stage preprocess,verify
modal run --detach modal_app.py --stage all  # download, preprocess, verify
```

Use `--detach` so the work survives a closed terminal. Every stage is
resumable: finished series and finished scans are skipped on a re-run. Scans
processed by another version of the code, or with other settings, are redone.

`probe` runs on scans chosen to include the awkward cases, writes to a folder of
its own, and reports time and memory, so the cost of the full run is known
before it is spent. `preprocess` refuses to run from a folder with uncommitted
changes, because `build_info.json` records the commit the dataset came from.

If the CT files already sit in another Modal Volume, as
`raw/LIDC-IDRI/<PatientID>/<StudyUID>/<SeriesUID>/*.dcm`, name it instead of
downloading them again. It is mounted read-only:

```bash
NODES_VOLUME=nodes-data NODES_RAW_VOLUME=my-ct-files \
    modal run modal_app.py --stage preprocess,verify
```

### Retrieving the output

Add `--save DIR` to a run to get its tables, reports and logs in `DIR` when it
ends. The arrays are large and stay in the Volume:

```bash
modal volume get nodes-data processed ./processed
modal volume get nodes-data logs ./logs
modal volume get nodes-data results ./results

modal volume get nodes-data processed/data_flow.csv -        # straight to stdout
modal volume get nodes-data processed/split_patients.csv -
```

Then check the copy. A block lost in transfer reads back as zeros, in a file of
the right size that opens without an error, so nothing else will tell you:

```bash
(cd processed && sha256sum -c SHA256SUMS)    # every line must end in OK
```

### Trying it first, locally

`dry_run.py` runs the same functions on four real series on a CPU, so the code
path is proven before any Modal credit is spent.

```bash
python3 -m venv .venv-local
.venv-local/bin/pip install modal
.venv-local/bin/pip install \
    $(.venv-local/bin/python -c "import modal_app; print(*modal_app.PIP)")
.venv-local/bin/python dry_run.py --root ./dryrun
```

The second install takes the exact versions the Modal image uses. The dry run
picks the three smallest series holding a qualifying nodule plus one without a
nodule contour, so both the positive and the negative-slice paths execute. It
then opens every expected output rather than only checking that it exists, and
writes `dryrun/dryrun_report.csv`. Exit code 0 means the pipeline ran and all
outputs are readable.

---

## Inclusion criteria

Applied at three levels. Counts for every line are written to `data_flow.csv`.

| Level | Requirement | Origin | Rationale |
|---|---|---|---|
| Scan | slice thickness ≤ 2.5 mm | LUNA16 | thicker slices blur small nodules |
| Nodule | marked by ≥ 3 of 4 radiologists | LUNA16 | excludes nodules the majority did not see |
| Nodule | median diameter ≥ 3 mm | LUNA16 | the LIDC-IDRI nodule size boundary |
| Nodule | median-high malignancy ≥ 3 | added here | drops nodules rated unlikely to be malignant |
| Slice | cross-section ≥ 7.07 mm² | added here | a circle of 3 mm diameter |

LUNA16 is the challenge of Setio et al. (2017). The last two criteria are not
part of it. LUNA16 also leaves out scans with uneven slice spacing; here they
stay, flagged in the metadata.

**Readers are counted, not annotations.** pylidc does not record who drew a
contour, and some readers drew one nodule in two pieces. The reading session of
every contour is therefore recovered from the original XML files. A reader with two
pieces counts once: one vote in the consensus mask, the larger diameter, and the
higher rating.

The slice criterion is expressed in **square millimetres, not pixels**, because
pixel spacing varies between scans in this collection; a pixel threshold would
mean a different physical size on every scan.

A slice is also dropped when a **non-qualifying** annotated nodule overlaps it,
so a visible nodule is never labelled as background.

### Negative slices

128 scans carry no nodule contour from any reader, and each contributes ten
slices with an empty mask, evenly spaced over the 30–70 % depth range so they
fall inside the lung.

These scans are **not** free of nodules. LIDC-IDRI records nodules below 3 mm by
a single point, without a contour, and 109 of the 128 scans have at least one. A
slice that may show such a nodule, because it lies within half of 3 mm plus half
the slice thickness of the point, is replaced by the nearest slice that does not.

Nodule slices keep their place when a point mark falls on them, and the
`small_nodule_marks` column counts the marks.

### Other processing decisions

- slices are ordered by the z coordinate of `ImagePositionPatient`; where several
  files share one z, the lowest `InstanceNumber` is kept
- stored values become Hounsfield units through the rescale slope and intercept
  of each file
- intensities are windowed to **[−1000, 400] HU** and min-max normalised to
  [0, 1]
- images and masks would be resized to 512 × 512, bilinear and nearest
  respectively; every series used here already has that size, so nothing changes
- **no lung-field masking**; it would set most pixels to exactly zero, which
  distorts later analysis, and the source does not require it

---

## Data split

The 80 / 10 / 10 split is made over **patients, not slices**, so no patient
appears in more than one subset. It is also stratified: patients with nodules
and patients who only contribute negative slices were split separately, so every
subset contains both. Shuffling used a fixed seed.

The assignment is stored in `nodes_lib/data/split_patients.csv` and reused, so a
patient never changes subset when the dataset is rebuilt. With other inclusion
criteria other patients qualify; set `split_file = ""` in `config.py` to draw a
new split with the same seed.

Because patients contribute unequal numbers of slices, the resulting *slice*
proportions are not exactly 80 / 10 / 10. The actual figures appear in the
`pack` progress log.

---

## Output layout

```
processed/
  images_{train,val,test}.npy    float16, (n, 512, 512), range [0, 1]
  masks_{train,val,test}.npy     uint8,   (n, 512, 512), values {0, 1}
  bodies_{train,val,test}.npy    uint8,   (n, 512, 512), patient body mask
  meta_{train,val,test}.csv      one row per slice, 18 columns
  nodules.csv                    one row per annotated nodule of all 1,018 scans
  scans.csv                      one row per scan: why it was kept, acquisition details
  split_patients.csv             patient_id, split, has_nodule_patient
  data_flow.csv                  count at each criterion
  build_info.json                commit, settings, versions, hardware, time, memory
  SHA256SUMS                     checksum of every file above, written by pack
  per_scan/                      per-scan intermediates, kept for re-packing
annotations/
  LIDC-XML-only.zip              original annotation files from TCIA
  index.json                     reader of every contour, and every point mark
results/verify/
  verify_report.csv              one row per check
  verify_summary.json            pass / fail / info counts and totals
  slice_sha256.csv               one hash per slice and array
logs/
  progress_<stage>[_<worker>].csv   one row per event
  progress_all.csv                  merged and time-ordered
```

### `meta_*.csv` columns

| Column | Meaning |
|---|---|
| `index` | row position, matching the slice index in the `.npy` arrays |
| `patient_id` | LIDC-IDRI patient identifier |
| `series_uid` | DICOM series instance UID |
| `slice_index` | slice position within the original scan, in z order from 0 |
| `slice_z_mm` | z coordinate of the slice in the DICOM file |
| `has_nodule` | 1 if the mask is non-empty, 0 for a negative slice |
| `n_nodules` | qualifying nodules intersecting this slice |
| `nodule_ids` | their `nodule_id` in `nodules.csv`, separated by `;` |
| `nodule_area_mm2` | mask area in square millimetres |
| `malignancy_max` | highest median-high malignancy among them |
| `readers_min` | fewest readers among them, 3 or 4 |
| `small_nodule_marks` | point marks of nodules < 3 mm that this slice may show |
| `non_nodule_marks` | the same for point marks of lesions ≥ 3 mm that a reader judged not to be nodules |
| `pixel_spacing_mm` | in-plane spacing after resizing |
| `slice_thickness_mm` | DICOM slice thickness |
| `slice_spacing_mm` | median distance between consecutive slices |
| `uniform_spacing` | 0 if that distance varies within the scan |
| `manufacturer` | scanner manufacturer |

The spacing columns exist so that boundary metrics such as Hausdorff distance
can be reported in millimetres rather than pixels.

`nodules.csv` gives every nodule its number of annotations and readers, median
diameter, rating, position, and a `status`: `qualifying`, or the first criterion
it failed. `scans.csv` gives every scan a `status` and its scanner, kernel, dose
settings, orientation, rescale values and slice spacing.

### Images for testing beyond the criteria

`--stage evaluation` is optional and writes to `evaluation/`, apart from the
dataset. It holds every slice on which any reader drew a nodule, for the test
patients and the patients who are not in the dataset, with one mask per reader.
It serves to test a trained model on what the inclusion criteria leave out. The
file layout is described in `nodes_lib/evaluation.py`.

### Progress logs

Every stage appends one row per event and flushes immediately, so a crash never
loses earlier rows. Columns: `timestamp_utc`, `stage`, `worker`, `step`,
`status`, `current`, `total`, `percent`, `elapsed_s`, `step_elapsed_s`, `eta_s`,
`rate_per_s`, `message`, `metrics`. `status` is one of `start`, `progress`,
`done`, `skip`, `info`, `warning`, `error`. On Modal, the first row of every call
names the processor, the cloud provider and the region it ran in.

---

## The verify stage

Sixteen groups of checks, reading only what the pipeline produced, and every
slice of it. A **FAIL** aborts the pipeline; an **INFO** row reports a figure
without judging it.

| # | Check | What it guarantees |
|---|---|---|
| 1 | files present | every array and table exists |
| 2 | shapes agree | images, masks and bodies have equal length and size |
| 3 | metadata rows match | one row per slice, index runs 0…n−1 with no gaps |
| 4 | no patient leakage | no patient appears in two subsets |
| 5 | split table consistent | `split_patients.csv` agrees with the metadata |
| 6 | image value range | images lie in [0, 1] after windowing |
| 7 | mask values binary | masks and body masks contain only 0 and 1 |
| 8 | inclusion criteria held | every retained slice meets the area threshold, every retained nodule the nodule criteria, and `nodules.csv` adds up to `data_flow.csv` |
| 9 | masks match metadata | `has_nodule = 0` slices have empty masks, `has_nodule = 1` slices do not, and the mask area equals the recorded area |
| 10 | body mask sane | plausible coverage, never empty, and it contains the nodule mask |
| 11 | physical spacing present | spacing values are positive |
| 12 | data flow adds up | `data_flow.csv` totals match the packed slices |
| 13 | checksums match | every file is still what `pack` wrote |
| 14 | negative slices clean | no negative slice may show a nodule < 3 mm marked by any reader |
| 15 | split unchanged | every patient is in the subset of the stored assignment |
| 16 | source series intact | no DICOM file is missing, and every slice used lies where the contours expect it |

---

## Repository contents

| Path | Purpose |
|---|---|
| `modal_app.py` | Modal entry point: image definition, one function per unit of work, and the `--stage` driver. Pins dependency versions and fails the image build if any import is broken. |
| `dry_run.py` | Local CPU dry-run of every stage on four real series; opens every output and writes `dryrun_report.csv`. |
| `nodes_lib/config.py` | Every setting in one dataclass: sources, inclusion criteria, windowing, negative slices, split, and derived paths. |
| `nodes_lib/download.py` | Joins the pylidc scan table with the TCIA series list into `manifest.csv`, then downloads and unpacks each series with retries, skipping any already complete. |
| `nodes_lib/annotations.py` | Reads the original XML files: which reader drew each contour, and the point marks pylidc does not store. |
| `nodes_lib/dicom.py` | Reads one series: slice order, Hounsfield units, acquisition details. |
| `nodes_lib/preprocess.py` | Clusters annotations into nodules, applies the criteria, builds consensus and body masks, windows intensities, and writes per-scan intermediates. Then `pack` aggregates them into arrays and tables. |
| `nodes_lib/verify.py` | The sixteen groups of checks above. |
| `nodes_lib/probe.py` | Runs every stage on a few scans and reports time and memory. |
| `nodes_lib/evaluation.py` | The optional test images. |
| `nodes_lib/checksums.py` | Writes and checks `SHA256SUMS`, in the format `sha256sum -c` reads. |
| `nodes_lib/runinfo.py` | Versions, hardware and memory for `build_info.json`. |
| `nodes_lib/progress.py` | CSV progress logging with ETA and running metrics, plus the log merger. |
| `nodes_lib/compat.py` | Shims so pylidc 0.2.3 runs on Python 3.12 and NumPy ≥ 1.24: restores the removed `np.int`/`np.float`/`np.bool` aliases and `configparser.SafeConfigParser`. |
| `nodes_lib/data/split_patients.csv` | The patient split of the dataset. |

### Configuration

All settings live in `nodes_lib/config.py`. Change them there rather than in a
stage module, so the documentation and the code cannot drift apart.

### Modal volume

The pipeline writes to a volume named `nodes-data`. Set the environment variable
`NODES_VOLUME` to use another one, and `NODES_RAW_VOLUME` to read the CT files
from a volume that already holds them.

### A note on pylidc

pylidc 0.2.3 is the current release and still imports `pkg_resources`, which
recent setuptools no longer ships. `setuptools==78.1.0` is therefore pinned in
the Modal image, and `_check_imports` runs at **image build time** so a broken
dependency fails the build instead of the first job.

---

## Changes in version 2.0.0

The dataset on
[Kaggle](https://www.kaggle.com/datasets/zidanhaidar/lidc-idri-preprocessed-lung-nodule-segmentation)
is this version since 2 January 2027. It was built with commit `e6b1d08`.

- Readers are counted instead of annotations. Two nodules had three annotations
  from only two readers and no longer qualify, so 933 nodules remain. One patient,
  LIDC-IDRI-0753 of the training subset, leaves with them.
- The consensus mask gives every reader one vote. A reader who had drawn a nodule
  in two pieces used to count as two readers, which made the mask too small. This
  changes the masks of 151 slices in 12 patients, none of them in the test subset,
  and adds 18 slices whose cross-section had fallen below the area criterion or
  vanished.
- Ratings and diameters count every reader once too. Six retained nodules get a
  higher rating, which changes `malignancy_max` on 83 slices. Twelve of the 18 added
  slices carry such a rating too.
- Negative slices no longer show a marked nodule < 3 mm. 100 of the 1,280 were
  replaced.
- The dataset now has 6,975 slices, 5,695 of them with a nodule, from 669
  patients. Apart from the points above, every slice kept its image, its mask and
  its subset.
- `nodules.csv`, `scans.csv` and `build_info.json` are new, and `meta_*.csv` has
  seven more columns. `nodule_in_lung_frac` is gone: lung-field masking was never
  applied, so it was always 1.
- `clean_scans` and `clean_slices` in `data_flow.csv` are now called
  `negative_scans` and `negative_slices`, because those scans are not free of
  nodules.

---

## Data source and licence

LIDC-IDRI is obtained from The Cancer Imaging Archive. This repository contains
**code only**, no imaging data. Check the licence terms on the collection page
before redistributing any derived data.

## References

Armato, S. G., McLennan, G., Bidaut, L., et al. (2011). The Lung Image Database
Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed
reference database of lung nodules on CT scans. *Medical Physics*, 38(2),
915–931.

Clark, K., Vendt, B., Smith, K., et al. (2013). The Cancer Imaging Archive
(TCIA): maintaining and operating a public information repository. *Journal of
Digital Imaging*, 26(6), 1045–1057. doi:10.1007/s10278-013-9622-7

Setio, A. A. A., Traverso, A., de Bel, T., et al. (2017). Validation,
comparison, and combination of algorithms for automatic detection of pulmonary
nodules in computed tomography images: The LUNA16 challenge. *Medical Image
Analysis*, 42, 1–13. doi:10.1016/j.media.2017.06.015
