"""NODES: a reproducible preprocessing pipeline for LIDC-IDRI.

Three stages, each runnable on its own: download the CT series from TCIA,
preprocess them under the LUNA16 inclusion criteria, and verify the packed
dataset. Nothing here imports a deep-learning framework; the pipeline produces
data, it does not train on it.
"""
__version__ = "1.0.0"
