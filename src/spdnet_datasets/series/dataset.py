"""``CovarianceSeries``: a series of covariance tokens per sample of a main loader.

The wrapped loader keeps its role: fetch, class selection, labels, groups and named splits all
come from it. The wrapper reads each sample in its structured form (``structured_raw``), cuts it
into tokens (:mod:`~spdnet_datasets.series.modes`), estimates one ``p x p`` covariance per token
and caches the unscaled result under ``<cache_dir>/series/<name>/`` through
:func:`spdnet_datasets.core.fetch.run_pipeline`.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..core.estimators import NotSPDError, check_spd, estimate_covariance
from ..core.fetch import params_hash, run_pipeline
from ..core.normalize import geometric_scale
from .modes import get_mode

__all__ = ["CovarianceSeries", "collate_series"]

SUBSETS = (None, "train", "val", "test")
# loaders built by name with their own default estimator (SCM) rather than Ledoit-Wolf:
# DeepHS-Fruit recomputes its 224 x 224 covariances from the raw cubes (n >> 2p, no sample
# lost), and Ledoit-Wolf would only rebuild that costly loader cache
LOADER_ESTIMATOR_FIXED = {"deephsfruit"}
# adapters built from objects (a MOABB dataset and paradigm, a nilearn fetcher): instances only
ADAPTERS = {"MOABBCovariances": "moabb", "NilearnConnectomes": "nilearn"}
# loaders built by name store the samples their preprocessing drops for a global n < 2p (the
# tokens have their own n_t): series_samples() then exposes them (silent or empty data stay out)
RECOVER = {"esc50": {"min_frames": 1}, "gtzan": {"min_frames": 1},
           "birdset_xcm": {"min_frames": 1}, "ntu120": {"min_frames": 1},
           "dopnet": {"min_frames": 1}, "rices90": {"min_pixels": 1}}


def _registry_name(ds):
    from ..manager import DatasetManager

    if type(ds).__name__ in ADAPTERS:
        return ADAPTERS[type(ds).__name__]
    for name, cls in DatasetManager.DATASETS.items():
        if type(ds) is cls and not name.endswith("_legacy"):
            return name
    raise ValueError(f"{type(ds).__name__} is not a registered dataset")


def _build_loader(name, mode, loader_kwargs):
    from .. import audio, hyperspectral, radar_microdoppler, sar  # noqa: F401  (registration)
    from ..manager import DatasetManager

    if name in ADAPTERS.values():
        raise ValueError(f"{name!r} is an adapter: build it (e.g. MOABBCovariances(dataset, "
                         "paradigm) or NilearnConnectomes('adhd')) and pass the instance")
    if name not in DatasetManager.DATASETS:
        raise ValueError(f"Unknown dataset {name!r}")
    # Ledoit-Wolf for the loader's own covariance: a sample must not be dropped because its
    # single p x p covariance is singular (the tokens are checked one by one); exclusions of
    # the preprocessing (silence, too few frames or pixels, empty files) are kept.
    base = {} if name in LOADER_ESTIMATOR_FIXED else {"estimator": "ledoit_wolf"}
    base.update(RECOVER.get(name, {}))
    kwargs = {**base, **mode.loader_defaults, **(loader_kwargs or {})}
    for key in mode.allowed:  # before building: a refused loader is not built
        if "." not in key and key in kwargs:
            _check_allowed(name, mode, key, kwargs[key])
    if kwargs.get("subset") not in (None, "all"):
        raise ValueError("the wrapped loader must expose every sample: pass subset to "
                         "CovarianceSeries, not to the loader")
    return DatasetManager.DATASETS[name](**kwargs)


_MISSING = object()


def _setting(ds, key, settings):
    """Loader setting ``key`` (settings first, then attributes, class attributes included); a
    dotted path is read attribute by attribute."""
    if key in settings:
        return settings[key]
    value = ds
    for part in key.split("."):
        value = getattr(value, part, _MISSING)
        if value is _MISSING:
            break
    return value


def _check_allowed(name, mode, key, value):
    allowed = mode.allowed[key]
    if value is _MISSING or value not in allowed:
        got = "no such setting" if value is _MISSING else repr(value)
        raise ValueError(
            f"{name}/{mode.name} is only defined for {key} in {allowed!r}, got {got}. The "
            f"loader still gives its single covariances; it has no covariance-series mode "
            "for this setting.")


def _check_loader(ds, mode, overridden=(), name=None):
    """The loader instance must match the mode's loader settings (except those the user
    overrode with ``loader_kwargs``), hold one of the values the mode is restricted to
    (``mode.allowed``, never overridable) and expose every sample."""
    if getattr(ds, "subset", None) is not None:
        raise ValueError("the wrapped loader was built with subset="
                         f"{ds.subset!r}: build it with subset=None and pass subset to "
                         "CovarianceSeries")
    settings = _settings(ds)
    for key, value in mode.loader_defaults.items():
        if key not in overridden and key in settings and settings[key] != value:
            raise ValueError(f"mode {mode.name!r} needs a loader with {key}={value!r}, got "
                             f"{settings[key]!r}")
    for key in mode.allowed:
        _check_allowed(name or type(ds).__name__, mode, key, _setting(ds, key, settings))


def _settings(ds):
    """Loader settings: attributes, feature and fetch arguments."""
    out = dict(vars(ds))
    for key in ("feature_kwargs", "fetch_kwargs", "_fetch", "_fetch_kwargs"):
        extra = getattr(ds, key, None)
        if isinstance(extra, dict):  # ``_fetch`` is a method of some loaders
            out.update(extra)
    return out


def _labels(ds):
    """Labels of the loader samples (``labels``, or ``targets`` for the SAR loaders)."""
    labels = getattr(ds, "labels", None)
    return np.asarray(labels if labels is not None else ds.targets)


def _source_key(ds, mode):
    """Identity of the wrapped samples: loader class, cached stage, the loader settings of the
    mode and the exposed rows."""
    bunch = getattr(ds, "bunch", None) or getattr(ds, "_bunch", None) or {}
    paths = getattr(ds, "paths", None) or {}  # adapters (MOABB, nilearn)
    stage = (bunch.get("covariance_path") or bunch.get("processed_path")
             or getattr(ds, "_processed", None) or paths.get("processed_dir"))
    index = np.asarray(getattr(ds, "_index", np.arange(len(ds))))
    labels = _labels(ds)
    settings = _settings(ds)
    return {"loader": type(ds).__name__, "data_dir": str(getattr(ds, "data_dir", "")),
            "stage": str(stage), "index": params_hash({"i": index.tolist()}),
            "labels": params_hash({"y": labels.tolist()}), "n": len(ds),
            "settings": {k: str(settings.get(k)) for k in sorted(mode.loader_defaults)}}


def _estimate(obs, estimator, min_n, distinct=False):
    """``(covariance or None, mean, n)`` of one token; ``None`` when the token is degenerate
    (fewer than ``min_n`` observations, or distinct observations with ``distinct``)."""
    X = np.asarray(obs, dtype=np.float64)
    n, p = X.shape
    mean = X.mean(axis=0) if n else np.zeros(p)
    n_eff = len(np.unique(X, axis=0)) if distinct and n else n
    if n_eff < min_n or not np.all(np.isfinite(X)):
        return None, mean, n
    C = estimate_covariance(X, estimator, check=False)
    try:
        check_spd(C)
    except NotSPDError:
        return None, mean, n
    return C, mean, n


def _valid(X):
    return X[np.isfinite(X).all(axis=1) & (X != 0).any(axis=1)]


class CovarianceSeries(Dataset):
    """Covariance series built from a main loader.

    ``series[i] -> ((tokens, mask[, mean]), label)``:

    - ``tokens``: ``(S_i, p, p)`` float64, one SPD matrix per token, multiplied by the scale
      ``s`` fitted on the training tokens; masked tokens are identity matrices;
    - ``mask``: ``(S_i,)`` bool, ``False`` for a masked token (too few observations, or too
      few distinct ones for a mode with ``count_distinct``, constant, not SPD);
    - ``mean`` (``return_mean=True``): ``(S_i, p)`` float64 token means times ``sqrt(s)``
      (zero for a masked token).

    A sample whose tokens are all masked carries no covariance: it is left out of the
    exposed samples and of every split, and counted by :meth:`describe` (``n_empty``), like
    the samples a loader discards for too few observations.

    ``S_i`` varies from sample to sample when the sample length does (audio clips, Dop-NET
    gestures): use :func:`collate_series`, which pads with masked identity tokens.

    Parameters
    ----------
    dataset : str or loader instance
        Registered name (``"esc50"``, ``"hyperleaf"``, ...), or a loader built with
        ``subset=None``.
    mode : str, optional
        Mode of :data:`~spdnet_datasets.series.modes.SERIES_MODES` (default: the dataset's
        first mode).
    split : str, optional
        Split of the loader whose training part fits the scale (default: the loader's
        ``split``).
    subset : {None, "train", "val", "test"}
        Part of ``split`` exposed (``None``: every sample, and :attr:`splits` indexes them).
    loader_kwargs : dict, optional
        Arguments of the loader when ``dataset`` is a name (``data_dir``, ``cache_dir``,
        ``fold``, ``band_step``...); they update the mode's ``loader_defaults``. By default
        the loader estimates its own covariance with Ledoit-Wolf, so that no sample is lost
        because its single covariance is singular (pass ``estimator`` to change it).
    estimator : {"scm", "ledoit_wolf", "tyler", "student"}, optional
        Default: the mode's estimator.
    allow_small_n : bool, optional
        Accept tokens with fewer than ``2p`` observations; they are then estimated with
        Ledoit-Wolf, whatever ``estimator``. Default: the mode's (``False`` except for the
        documented large-p derogations).
    return_mean : bool
    normalize : bool
        Multiply the tokens by the geometric scale fitted on the unmasked training tokens.
    recover : bool
        When the loader has a ``series_samples()`` hook (audio, NTU, Dop-NET, Rices), wrap the
        copy it returns: every sample of its preprocessing, including those whose own
        ``p x p`` covariance needs ``2p`` observations they do not have (splits rebuilt by the
        loader's rules, groups kept). Built by name, such loaders store their short samples
        (``min_frames=1`` or ``min_pixels=1``); silent or empty samples stay excluded.
    cache_dir, force
        Series cache (default ``SPDNET_CACHE_DIR``), recompute.
    verbose : bool
    **params
        Tokenizer parameters of the mode (every default can be overridden).

    Raises
    ------
    ValueError
        When the parameters give tokens with fewer than ``2p`` observations on a typical
        sample (unless ``allow_small_n``), or an unknown dataset, mode or parameter.
    """

    def __init__(self, dataset, mode=None, *, split=None, subset=None, loader_kwargs=None,
                 estimator=None, allow_small_n=None, return_mean=False, normalize=True,
                 recover=True, cache_dir=None, force=False, verbose=True, **params):
        if subset == "all":
            subset = None
        if subset not in SUBSETS:
            raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
        if isinstance(dataset, str):
            self.name = dataset
            self.mode = get_mode(dataset, mode)
            self.loader = _build_loader(dataset, self.mode, loader_kwargs)
        else:
            if loader_kwargs:
                raise ValueError("loader_kwargs only apply when dataset is a name")
            self.name = _registry_name(dataset)
            self.mode = get_mode(self.name, mode)
            self.loader = dataset
        _check_loader(self.loader, self.mode, set(loader_kwargs or ()), self.name)
        self.n_loader = len(self.loader)  # samples with a p x p covariance in the loader
        if recover and callable(getattr(self.loader, "series_samples", None)):
            self.loader = self.loader.series_samples()
        given = set(params)
        self.params = self.mode.resolve(**params)
        for key in self.mode.from_loader:  # e.g. the sampling rate of the EEG epochs
            if key not in given:
                self.params[key] = getattr(self.loader, key)
        if allow_small_n is None:
            allow_small_n = self.mode.allow_small_n
        self.estimator = "ledoit_wolf" if allow_small_n else (estimator or self.mode.estimator)
        self.allow_small_n = allow_small_n
        self.return_mean = return_mean
        self.normalize = normalize
        self.verbose = verbose
        splits = getattr(self.loader, "splits", {}) or {}
        self.split = split if split is not None else getattr(self.loader, "split", None)
        if self.split is None and "recommended" in splits:
            self.split = "recommended"
        if (normalize or subset is not None or self.mode.standardize) and self.split not in splits:
            raise ValueError(f"Unknown split {self.split!r}; available: {sorted(splits)}")
        self._standardization = None
        if self.mode.standardize:
            self._standardization = self._fit_standardization(splits[self.split]["train"])
        self._check_sizes()
        self._load(cache_dir, force)
        self._setup_split(subset)

    # -- tokens -------------------------------------------------------------
    def structured(self, i, standardize=True):
        """Structured sample ``i`` of the loader (unscaled), axes ``mode.axes``, after the
        mode's ``prepare`` and (``standardize``) its standardisation."""
        x = np.asarray(self.mode.source(self.loader, int(i)))
        if self.mode.prepare is not None:
            x = self.mode.prepare(x)
        if standardize and self._standardization is not None:
            mu, sd = self._standardization
            x = (x - mu) / sd
        return x

    def _fit_standardization(self, train, max_samples=1000):
        """Means and standard deviations of the training samples (at most ``max_samples``,
        evenly spread), per variable (``"last"``) or per trailing element (``"element"``)."""
        train = np.unique(np.asarray(train, dtype=int))
        train = train[np.unique(np.linspace(0, len(train) - 1, max_samples).round().astype(int))]
        s = q = n = 0.0
        for i in train:
            x = self.structured(i, standardize=False).astype(np.float64)
            x = x.reshape(-1, x.shape[-1]) if self.mode.standardize == "last" else x
            ok = np.isfinite(x)
            s = s + np.where(ok, x, 0).sum(0)
            q = q + np.where(ok, x * x, 0).sum(0)
            n = n + ok.sum(0)
        mu = s / np.maximum(n, 1)
        sd = np.sqrt(np.maximum(q / np.maximum(n, 1) - mu ** 2, 0)) + 1e-12
        return mu, sd

    def tokenize(self, i):
        """``(observations, positions)`` of loader sample ``i`` (see
        :mod:`~spdnet_datasets.series.tokenizers`), invalid observations dropped."""
        obs, pos = self.mode.tokenize(self.structured(i), **self.params)
        if self.mode.drop_invalid:
            obs = [_valid(o) for o in obs]
        return obs, pos

    def _check_sizes(self, n_samples=9):
        """``ValueError`` when the nominal tokens are too small: the smallest token of each of
        ``n_samples`` samples evenly spread, observations not filtered; their median is compared
        with ``2p`` (a short sample alone does not raise: its small tokens are masked)."""
        rows = np.unique(np.linspace(0, len(self.loader) - 1, n_samples).round().astype(int))
        sizes, counts = [], []
        for i in rows:
            obs, _ = self.mode.tokenize(self.structured(i, standardize=False), **self.params)
            p = obs[0].shape[1]
            sizes.append(min(len(o) for o in obs))
            counts.append(len(obs))
        S = int(np.median(counts))
        if S < self.mode.min_tokens:
            raise ValueError(
                f"{self.name}/{self.mode.name} with {self.params}: {S} tokens (median over "
                f"{len(rows)} samples), fewer than {self.mode.min_tokens}: the samples are too "
                "short for these windows. Shorten the windows (never below 2p) or use another "
                "mode.")
        n_t = int(np.median(sizes))
        if n_t < self.mode.min_n_over_p * p and self.allow_small_n:
            warnings.warn(
                f"{self.name}/{self.mode.name}: tokens of {n_t} observations (median over "
                f"{len(rows)} samples) for p = {p}, n_t / p = {n_t / p:.2f} < "
                f"{self.mode.min_n_over_p:g}; the tokens are estimated with Ledoit-Wolf "
                "(allow_small_n=True).", UserWarning, stacklevel=3)
        if n_t < self.mode.min_n_over_p * p and not self.allow_small_n:
            raise ValueError(
                f"{self.name}/{self.mode.name} with {self.params}: tokens of {n_t} observations "
                f"(median over {len(rows)} samples) for p = {p}, fewer than "
                f"{self.mode.min_n_over_p:g}p = {int(np.ceil(self.mode.min_n_over_p * p))}. "
                "Enlarge the windows, reduce p (n_channels, band_window) or pass "
                "allow_small_n=True (Ledoit-Wolf).")

    def _min_n(self, p):
        """Fewest observations of an unmasked token."""
        return 2 if self.allow_small_n else int(np.ceil(self.mode.min_n_over_p * p))

    def _compute(self, out_dir):
        out_dir = Path(out_dir)
        n = len(self.loader)
        tokens, means, counts = [], [], []
        for i in range(n):
            obs, _ = self.tokenize(i)
            covs, mus, ns = zip(*(_estimate(o, self.estimator, self._min_n(o.shape[1]),
                                            self.mode.count_distinct)
                                  for o in obs), strict=True)
            tokens.append(covs)
            means.append(mus)
            counts.append(ns)
            if self.verbose and (i + 1) % 1000 == 0:
                print(f"  {self.name}/{self.mode.name}: {i + 1}/{n} samples")
        lengths = np.array([len(t) for t in tokens])
        s_max, p = int(lengths.max()), len(means[0][0])
        T = np.lib.format.open_memmap(out_dir / "tokens.npy", "w+", np.float64, (n, s_max, p, p))
        M = np.zeros((n, s_max, p))
        mask = np.zeros((n, s_max), bool)
        n_obs = np.zeros((n, s_max), np.int64)
        eye = np.eye(p)
        for i, (covs, mus, ns) in enumerate(zip(tokens, means, counts, strict=True)):
            T[i] = eye
            for k, (c, m, nk) in enumerate(zip(covs, mus, ns, strict=True)):
                if c is not None:
                    T[i, k], mask[i, k] = c, True
                M[i, k], n_obs[i, k] = m, nk
        T.flush()
        del T
        np.save(out_dir / "means.npy", M)
        np.save(out_dir / "mask.npy", mask)
        np.save(out_dir / "n_obs.npy", n_obs)
        np.save(out_dir / "lengths.npy", lengths)

    def _load(self, cache_dir, force):
        key = {"mode": self.mode.name, "params": self.params, "estimator": self.estimator,
               "allow_small_n": self.allow_small_n,
               "source": _source_key(self.loader, self.mode)}
        if self.mode.count_distinct:  # distinct observation rows for the 2p rule
            key["count_distinct"] = True
        if self._standardization is not None:  # fitted on the training part of the split
            key["standardization"] = params_hash({"mu": self._standardization[0].tolist(),
                                                  "sd": self._standardization[1].tolist()})

        def process(_, out_dir):
            (Path(out_dir) / "key.json").write_text(json.dumps(key, default=str, indent=1))

        run = run_pipeline(f"series/{self.name}", params=key, process_fn=process,
                           covariance_fn=lambda _, out: self._compute(out),
                           cache_dir=cache_dir, keep="keep_full", force=force)
        d = Path(run.covariance_dir)
        self.cache_path = d
        self._tokens = np.load(d / "tokens.npy", mmap_mode="r")
        self._means = np.load(d / "means.npy")
        self._mask = np.load(d / "mask.npy")
        self.n_obs = np.load(d / "n_obs.npy")
        self.lengths = np.load(d / "lengths.npy")

    # -- split and normalisation -------------------------------------------
    def _setup_split(self, subset):
        ds = self.loader
        splits = getattr(ds, "splits", {}) or {}
        valid = np.arange(self._mask.shape[1])[None] < self.lengths[:, None]
        # samples without any unmasked token carry no covariance: left out of every split and
        # of the exposed samples, and counted (describe(): n_empty, n_empty_parts)
        self.empty = ~(self._mask & valid).any(axis=1)
        keep = np.flatnonzero(~self.empty)
        self.n_empty_parts = {
            name: {part: int(self.empty[np.unique(np.asarray(idx, dtype=int))].sum())
                   for part, idx in parts.items()} for name, parts in splits.items()}
        position = np.full(len(ds), -1)
        position[keep] = np.arange(len(keep))
        splits = {name: {part: position[np.asarray(idx, dtype=int)][
                             position[np.asarray(idx, dtype=int)] >= 0]
                         for part, idx in parts.items()} for name, parts in splits.items()}
        self.scale = 1.0
        if self.normalize:
            train = keep[np.unique(splits[self.split]["train"])]
            mask = self._mask[train]
            if mask.any():
                self.scale = geometric_scale(np.asarray(self._tokens[train])[mask])
        index = keep
        assigned = np.zeros(len(keep), bool)
        for idx in splits.get(self.split, {}).values():
            assigned[np.asarray(idx, dtype=int)] = True
        # samples of the split in none of its parts (e.g. a guard band between parts)
        self.n_unassigned = int((~assigned).sum()) if self.split in splits else 0
        if subset is not None:
            index = keep[np.asarray(splits[self.split][subset], dtype=int)]
            splits = {}
        self.subset = subset
        self._index = index
        self.splits = splits
        self.labels = _labels(ds)[index]
        groups = getattr(ds, "groups", None)
        self.groups = None if groups is None else np.asarray(groups)[index]
        self.classes = list(getattr(ds, "classes", []))
        if self.verbose:
            if self.empty.any():
                print(f"CovarianceSeries({self.name!r}, {self.mode.name!r}): "
                      f"{int(self.empty.sum())} samples without any unmasked token left out")
            print(f"CovarianceSeries({self.name!r}, {self.mode.name!r}): {len(index)} samples, "
                  f"S <= {self._tokens.shape[1]}, p = {self._tokens.shape[-1]}, "
                  f"{100 * self.masked_fraction():.2f} % masked tokens, scale {self.scale:.3e}")

    # -- access ------------------------------------------------------------
    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        j = int(self._index[i])
        S = int(self.lengths[j])
        mask = self._mask[j, :S]
        tokens = np.array(self._tokens[j, :S])
        tokens[mask] *= self.scale
        out = (torch.from_numpy(tokens), torch.from_numpy(mask.copy()))
        if self.return_mean:
            out += (torch.from_numpy(self._means[j, :S] * np.sqrt(self.scale)
                                     * mask[:, None]),)
        y = self.labels[i]
        if getattr(self.loader, "task", None) == "regression":
            return out, torch.tensor(np.asarray(y, dtype=np.float64))
        return out, int(y)

    @property
    def loader_index(self):
        """Loader row of each exposed sample (``series[i]`` is loader sample
        ``loader_index[i]``; they differ when all-masked samples are left out)."""
        return self._index

    @property
    def num_classes(self):
        return len(self.classes)

    def get_num_classes(self):
        return len(self.classes)

    def masked_fraction(self):
        """Fraction of the tokens (up to each sample's length) that are masked."""
        valid = np.arange(self._mask.shape[1])[None] < self.lengths[:, None]
        return float(1 - self._mask[valid].mean())

    def describe(self):
        """Size of the series for the current parameters, and measured token statistics.

        Returns a dict with ``dataset``, ``mode``, ``family``, ``params``, ``S`` (largest number of
        tokens), ``S_median``, ``p``, ``n_t`` (median over the unmasked tokens), ``n_t_min``,
        ``n_t_over_p``, ``spd_fraction`` (unmasked tokens), ``kappa`` (5, 50 and 95 %
        quantiles of the condition number of the unmasked tokens, on at most 2 000 samples) and
        ``n_short`` (samples with fewer than the mode's ``min_tokens`` tokens: kept, padded by
        :func:`collate_series`), ``n_loader`` (samples of the wrapped loader, before
        :meth:`series_samples` recovers the others), ``n_empty`` (samples whose tokens are all
        masked: left out of the series and of every split), ``n_empty_parts`` (the same per
        part of ``split``), ``n_unassigned`` (kept samples in no part of ``split``, e.g. the
        guard band of a spatial split) and ``split``.

        The token statistics (``S``, ``n_t``, ``spd_fraction``, ``kappa``) cover every cached
        sample, the empty ones included.
        """
        p = self._tokens.shape[-1]
        valid = np.arange(self._mask.shape[1])[None] < self.lengths[:, None]
        n_ok = self.n_obs[self._mask]
        rows = np.unique(np.linspace(0, len(self._tokens) - 1, 2000).round().astype(int))
        eig = np.linalg.eigvalsh(np.asarray(self._tokens[rows])[self._mask[rows]])
        kappa = eig[:, -1] / eig[:, 0] if len(eig) else np.array([np.nan])
        n_t = float(np.median(n_ok)) if len(n_ok) else 0.0
        return {"dataset": self.name, "mode": self.mode.name, "family": self.mode.family,
                "params": dict(self.params),
                "S": int(self.lengths.max()), "S_median": float(np.median(self.lengths)),
                "p": int(p), "n_t": n_t, "n_t_min": int(n_ok.min()) if len(n_ok) else 0,
                "n_t_over_p": n_t / p, "spd_fraction": float(self._mask[valid].mean()),
                "kappa": [float(q) for q in np.quantile(kappa, [0.05, 0.5, 0.95])],
                "n_short": int((self.lengths < self.mode.min_tokens).sum()),
                "n_loader": int(self.n_loader), "n_empty": int(self.empty.sum()),
                "n_empty_parts": dict(self.n_empty_parts.get(self.split, {})),
                "n_unassigned": self.n_unassigned, "split": self.split}


def collate_series(batch):
    """Collate ``series[i]`` items of different lengths: pad with masked identity tokens.

    Returns ``((tokens (B, S, p, p), mask (B, S)[, mean (B, S, p)]), labels)``.
    """
    xs, ys = zip(*batch, strict=True)
    S = max(x[0].shape[0] for x in xs)
    p = xs[0][0].shape[-1]
    tokens = torch.eye(p, dtype=xs[0][0].dtype).repeat(len(xs), S, 1, 1)
    mask = torch.zeros(len(xs), S, dtype=torch.bool)
    for b, x in enumerate(xs):
        tokens[b, :len(x[0])] = x[0]
        mask[b, :len(x[1])] = x[1]
    out = (tokens, mask)
    if len(xs[0]) > 2:
        mean = torch.zeros(len(xs), S, p, dtype=xs[0][2].dtype)
        for b, x in enumerate(xs):
            mean[b, :len(x[2])] = x[2]
        out += (mean,)
    labels = torch.stack([torch.as_tensor(y) for y in ys])
    return out, labels
