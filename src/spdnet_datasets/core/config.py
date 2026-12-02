"""Locations of the datasets and of the preprocessing cache.

No absolute path is hard-coded in the dataset modules: they all resolve their
directories through these functions, which read environment variables.

- ``SPDNET_DATA_ROOT``: root of the read-only dataset copies, laid out as
  ``<root>/<DOMAIN>/<Name>`` (default ``~/spdnet_data``, with a warning once
  per process when the variable is not set).
- ``SPDNET_CACHE_DIR``: writable directory for downloads, preprocessed tensors
  and covariances (default ``~/.cache/spdnet_datasets``).
"""

import os
import warnings
from pathlib import Path

DEFAULT_DATA_ROOT = "~/spdnet_data"
DEFAULT_CACHE_DIR = "~/.cache/spdnet_datasets"
_warned_default_root = False  # the fallback warning is emitted once per process


def get_data_root() -> Path:
    """Return the dataset root (``$SPDNET_DATA_ROOT`` or ``~/spdnet_data``).

    Warns (``UserWarning``, once per process) when ``SPDNET_DATA_ROOT`` is not set
    and the default is used.
    """
    global _warned_default_root
    root = os.environ.get("SPDNET_DATA_ROOT")
    if root is None:
        root = DEFAULT_DATA_ROOT
        if not _warned_default_root:
            _warned_default_root = True
            warnings.warn(
                f"SPDNET_DATA_ROOT is not set: the datasets are looked for under "
                f"{Path(root).expanduser()}. Set SPDNET_DATA_ROOT, or pass data_dir=, "
                "to use another copy.", UserWarning, stacklevel=2)
    return Path(root).expanduser()


def get_cache_dir() -> Path:
    """Return the cache directory (``$SPDNET_CACHE_DIR`` or ``~/.cache/spdnet_datasets``)."""
    return Path(os.environ.get("SPDNET_CACHE_DIR", DEFAULT_CACHE_DIR)).expanduser()


def dataset_path(domain: str, name: str, data_dir=None) -> Path:
    """Directory of one dataset: ``data_dir`` if given, else ``<root>/<domain>/<name>``."""
    if data_dir is not None:
        return Path(data_dir).expanduser()
    return get_data_root() / domain / name
