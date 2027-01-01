# NODES

A reproducible preprocessing pipeline that turns the raw **LIDC-IDRI** chest CT
collection into a curated, standardised lung-nodule segmentation dataset.

Three stages run on [Modal](https://modal.com): download the CT series from
TCIA, preprocess them under the LUNA16 inclusion criteria, and verify the packed
result. No stage needs a GPU or a deep-learning framework — the pipeline
produces data, it does not train on it.

---

## Why this exists

LIDC-IDRI ships four independent radiologist annotations per scan and no
canonical inclusion rule. Published work therefore applies different criteria,
which makes results hard to compare. In this collection, requiring agreement
from at least three of four readers alone removes **1,099 of 2,291** clustered
nodules, so the choice of criterion is not a detail.

NODES fixes one explicit, citable criterion, applies it reproducibly, and
reports how many scans, nodules and slices survive each step.

What it adds over the raw source:

- inclusion criteria stated explicitly and applied identically to every scan
- ready-to-use binary masks at 512 × 512 from the 50 % consensus contour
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
modal run modal_app.py --stage download      # 1,018 CT series, ~125 GB, 8 containers
modal run modal_app.py --stage preprocess    # inclusion criteria + patient split
modal run modal_app.py --stage verify        # must report 0 FAIL
```

Several stages at once, or all three:

```bash
modal run modal_app.py --stage download,preprocess
modal run --detach modal_app.py --stage all
```

Use `--detach` so the work survives a closed terminal. Every stage is
resumable: finished series and finished scans are skipped on a re-run.

### Retrieving the output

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
.venv-local/bin/pip install numpy scipy scikit-image pandas pylidc pydicom \
    'SQLAlchemy<2' requests modal
.venv-local/bin/python dry_run.py --root ./dryrun
```

It picks the three smallest series holding a qualifying nodule plus one with no
annotations, so both the positive and the clean-slice paths execute. It then
opens every expected output rather than only checking that it exists, and
writes `dryrun/dryrun_report.csv`. Exit code 0 means the pipeline ran and all
outputs are readable.

---

## Inclusion criteria

Derived from the LUNA16 challenge (Setio et al., 2017) and applied at three
levels. Counts for every line are written to `data_flow.csv`.

| Level | Requirement | Rationale |
|---|---|---|
| Scan | slice thickness ≤ 2.5 mm | thicker slices blur small nodules |
| Nodule | marked by ≥ 3 of 4 radiologists | excludes nodules the majority did not see |
| Nodule | median diameter ≥ 3 mm | the LIDC-IDRI nodule size boundary |
| Nodule | median-high malignancy ≥ 3 | drops label-ambiguous low scores |
| Slice | cross-section ≥ 7.07 mm² | a circle of 3 mm diameter |

The slice criterion is expressed in **square millimetres, not pixels**, because
pixel spacing varies between scans in this collection; a pixel threshold would
mean a different physical size on every scan.

A slice is also dropped when a **non-qualifying** annotated nodule overlaps it,
so a visible nodule is never labelled as background.

Other processing decisions:

- masks come from the 50 % consensus contour
- intensities are windowed to **[−1000, 400] HU** and min-max normalised to
  [0, 1]
- images and masks are resized to 512 × 512, bilinear and nearest respectively
- **no lung-field masking**; it would set most pixels to exactly zero, which
  distorts later analysis, and the source does not require it
- scans with no annotations at all contribute *clean* slices with empty masks,
  taken from the 30–70 % depth range so they fall inside the lung

---

## Data split

The 80 / 10 / 10 split is made over **patients, not slices**, so no patient
appears in more than one subset. It is also stratified: patients with nodules
and patients without annotations are split separately, so every subset contains
both. Shuffling uses a fixed seed, so the split is reproducible.

Because patients contribute unequal numbers of slices, the resulting *slice*
proportions are not exactly 80 / 10 / 10. The actual figures appear in
`data_flow.csv` and in the `pack` progress log.

---

## Output layout

```
processed/
  images_{train,val,test}.npy    float16, (n, 512, 512), range [0, 1]
  masks_{train,val,test}.npy     uint8,   (n, 512, 512), values {0, 1}
  bodies_{train,val,test}.npy    uint8,   (n, 512, 512), patient body mask
  meta_{train,val,test}.csv      one row per slice, 12 columns
  split_patients.csv             patient_id, split, has_nodule_patient
  data_flow.csv                  count surviving each criterion
  SHA256SUMS                     checksum of every file above, written by pack
  per_scan/                      per-scan intermediates, kept for re-packing
results/verify/
  verify_report.csv              one row per check
  verify_summary.json            pass / fail / info counts and totals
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
| `slice_index` | slice position within the original scan |
| `has_nodule` | 1 if the mask is non-empty, 0 for a clean slice |
| `n_nodules` | qualifying nodules intersecting this slice |
| `nodule_area_mm2` | mask area in square millimetres |
| `malignancy_max` | highest median-high malignancy among them |
| `nodule_in_lung_frac` | fraction inside the lung mask; 1.0 when masking is off |
| `pixel_spacing_mm` | in-plane spacing after resizing |
| `slice_thickness_mm` | DICOM slice thickness |
| `slice_spacing_mm` | spacing between consecutive slices |

The last three exist so that boundary metrics such as Hausdorff distance can be
reported in millimetres rather than pixels.

### Progress logs

Every stage appends one row per event and flushes immediately, so a crash never
loses earlier rows. Columns: `timestamp_utc`, `stage`, `worker`, `step`,
`status`, `current`, `total`, `percent`, `elapsed_s`, `step_elapsed_s`, `eta_s`,
`rate_per_s`, `message`, `metrics`. `status` is one of `start`, `progress`,
`done`, `skip`, `info`, `warning`, `error`.

---

## The verify stage

Thirteen groups of checks, reading only what the pipeline produced, and every
slice of it. A **FAIL**
aborts the pipeline; an **INFO** row reports a figure without judging it.

| # | Check | What it guarantees |
|---|---|---|
| 1 | split files present | every array and metadata file exists |
| 2 | shapes agree | images, masks and bodies have equal length and size |
| 3 | metadata rows match | one row per slice, index runs 0…n−1 with no gaps |
| 4 | no patient leakage | no patient appears in two subsets |
| 5 | split table consistent | `split_patients.csv` agrees with the metadata |
| 6 | image value range | images lie in [0, 1] after windowing |
| 7 | mask values binary | masks and body masks contain only 0 and 1 |
| 8 | inclusion criteria held | every retained slice meets the area threshold |
| 9 | masks match metadata | `has_nodule = 0` slices have empty masks, `has_nodule = 1` slices do not, and the mask area equals the recorded area |
| 10 | body mask sane | plausible coverage, never empty, and it contains the nodule mask |
| 11 | physical spacing present | spacing values are positive |
| 12 | data flow adds up | `data_flow.csv` totals match the packed slices |
| 13 | checksums match | every file is still what `pack` wrote; INFO if the data was packed before checksums existed |

---

## Repository contents

| Path | Lines | Purpose |
|---|---|---|
| `modal_app.py` | 182 | Modal entry point: image definition, one function per unit of work, and the `--stage` driver. Pins dependency versions and fails the image build if any import is broken. |
| `dry_run.py` | 173 | Local CPU dry-run of all three stages on four real series; opens every output and writes `dryrun_report.csv`. |
| `nodes_lib/config.py` | 78 | Every setting in one dataclass: TCIA endpoint, inclusion criteria, windowing, clean-slice selection, split fractions, seed, and derived paths. |
| `nodes_lib/download.py` | 142 | Stage 0. Joins the pylidc scan table with the TCIA series list into `manifest.csv`, then downloads and unpacks each series with retries, skipping any already complete. |
| `nodes_lib/preprocess.py` | 302 | Stage 1. Per scan: clusters annotations into nodules, applies the three-level criteria, builds consensus and body masks, windows intensities, and writes per-scan intermediates. Then `pack` aggregates them, writes `data_flow.csv`, makes the stratified patient split, and assembles the large arrays with memory mapping. |
| `nodes_lib/verify.py` | 230 | Stage 2. The thirteen integrity checks above. |
| `nodes_lib/checksums.py` | 51 | Writes and checks `SHA256SUMS`, in the format `sha256sum -c` reads. |
| `nodes_lib/progress.py` | 136 | CSV progress logging with ETA and running metrics, plus the log merger. |
| `nodes_lib/compat.py` | 37 | Shims so pylidc 0.2.3 runs on Python 3.12 and NumPy ≥ 1.24: restores the removed `np.int`/`np.float`/`np.bool` aliases and `configparser.SafeConfigParser`, and writes the `~/.pylidcrc` pointing at the DICOM root. |
| `nodes_lib/__init__.py` | 8 | Package docstring and version. Imports nothing heavy. |

### Configuration

All settings live in `nodes_lib/config.py`. Change them there rather than in a
stage module, so the documentation and the code cannot drift apart.

### Modal volume

The pipeline uses a volume named `nodes-data`. To point it at an existing
volume, change `VOL_NAME` in `modal_app.py`.

### A note on pylidc

pylidc 0.2.3 is the current release and still imports `pkg_resources`, which
recent setuptools no longer ships. `setuptools==78.1.0` is therefore pinned in
the Modal image, and `_check_imports` runs at **image build time** so a broken
dependency fails the build instead of the first job.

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
