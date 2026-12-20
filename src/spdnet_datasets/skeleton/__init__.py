"""Skeleton datasets: one covariance of joint features per motion sequence.

- :mod:`.fpha`: FPHA, 3D hand pose, Ledoit-Wolf 63 x 63 or 21 x 21, official / cross-subject.
- :mod:`.hdm05`: HDM05, provided 93 x 93 covariances, stratified folds (no actor id).
- :mod:`.ntu120`: NTU RGB+D 120, body-part or joint features, official X-Sub / X-Setup.
"""

from .fpha import FPHADataset, fetch_fpha
from .hdm05 import HDM05Dataset, fetch_hdm05
from .ntu120 import NTURGBD120Dataset, fetch_ntu120

__all__ = [
    "FPHADataset",
    "HDM05Dataset",
    "NTURGBD120Dataset",
    "fetch_fpha",
    "fetch_hdm05",
    "fetch_ntu120",
]
