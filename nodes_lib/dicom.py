"""Reading one CT series: slice order, Hounsfield units, acquisition details.

Slices are ordered by the z coordinate of ImagePositionPatient, never by file
name or InstanceNumber. Where several files share one z, the file with the
lowest InstanceNumber is kept. pylidc does the same, so a slice number here and
a contour there mean the same slice; find_slice() checks that they do.

Headers are read for the whole series, pixels only for the slices that are kept.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

Z_TOL_MM = 0.01            # between the DICOM files and the annotation database
SPACING_TOL_MM = 0.01      # above this, slices are not evenly spaced
# Column in scans.csv -> DICOM attribute.
HEADER_FIELDS = {
    "manufacturer": "Manufacturer", "model": "ManufacturerModelName",
    "kernel": "ConvolutionKernel", "kvp": "KVP", "tube_current_ma": "XRayTubeCurrent",
    "contrast_agent": "ContrastBolusAgent", "patient_position": "PatientPosition",
    "orientation": "ImageOrientationPatient", "gantry_tilt_deg": "GantryDetectorTilt",
    "rows": "Rows", "columns": "Columns",
    "rescale_slope": "RescaleSlope", "rescale_intercept": "RescaleIntercept",
    "bits_stored": "BitsStored", "pixel_representation": "PixelRepresentation",
    "pixel_padding_value": "PixelPaddingValue",
    "patient_sex": "PatientSex", "patient_age": "PatientAge"}


def _text(value):
    """One readable string per header value; numbers lose their padding zeros."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if hasattr(value, "__iter__"):               # several values in one field
        return " ".join(_text(v) for v in value)
    return f"{float(value):g}"


def _summary(values):
    """One string per series. A number that varies between slices becomes
    'lowest to highest', anything else that varies is listed, separated by '|'."""
    texts = sorted({_text(v) for v in values})
    if len(texts) > 1 and all(isinstance(v, (int, float)) for v in values):
        return f"{float(min(values)):g} to {float(max(values)):g}"
    return "|".join(texts)


def read_series(folder, series_uid, workers=8):
    """Headers of one series. Returns (slices, acquisition): slices is a list of
    (z, path) in z order, acquisition one flat record for scans.csv."""
    import pydicom

    def head(name):
        path = os.path.join(folder, name)
        return path, pydicom.dcmread(path, stop_before_pixels=True)

    names = sorted(f for f in os.listdir(folder)
                   if f.endswith(".dcm") and not f.startswith("."))
    with ThreadPoolExecutor(workers) as pool:
        heads = [(p, h) for p, h in pool.map(head, names)
                 if str(h.SeriesInstanceUID).strip() == series_uid]
    at_z = {}
    for path, h in heads:
        z, number = float(h.ImagePositionPatient[2]), float(h.get("InstanceNumber") or 0)
        if z not in at_z or number < at_z[z][0]:
            at_z[z] = (number, path)
    slices = [(z, at_z[z][1]) for z in sorted(at_z)]
    gaps = np.diff([z for z, _ in slices])
    acq = {"n_files": len(heads), "n_slices": len(slices),
           "spacing_min_mm": float(gaps.min()), "spacing_max_mm": float(gaps.max()),
           "uniform_spacing": int(gaps.max() - gaps.min() <= SPACING_TOL_MM)}
    for column, attribute in HEADER_FIELDS.items():
        acq[column] = _summary([h.get(attribute) for _, h in heads])
    return slices, acq


def find_slice(slices, z):
    """Path of the slice at z. A contour must never land on a neighbouring slice."""
    gap, path = min((abs(s - z), p) for s, p in slices)
    if gap > Z_TOL_MM:
        raise RuntimeError(f"no DICOM slice at z = {z} mm, nearest is {gap:.3f} mm away")
    return path


def read_hu(path):
    """Pixels of one slice in Hounsfield units: stored value x slope + intercept."""
    import pydicom
    ds = pydicom.dcmread(path)
    hu = ds.pixel_array * ds.RescaleSlope + ds.RescaleIntercept
    return hu.astype(np.int16).astype(np.float32)
