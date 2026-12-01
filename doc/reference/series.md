# Covariance series

See {doc}`/guide/series` for the concepts and {doc}`/datasets/series_overview` for the
modes of every dataset.

## Dataset

```{eval-rst}
.. automodule:: spdnet_datasets.series.dataset
   :members: CovarianceSeries, collate_series
```

## Modes

```{eval-rst}
.. automodule:: spdnet_datasets.series.modes
   :members: SeriesMode, get_mode, window_overlap, format_overlap, FAMILIES

.. data:: SERIES_MODES

   ``{dataset: {mode: SeriesMode}}``; the first mode of a dataset is its default.
```

## Tokenizers

```{eval-rst}
.. automodule:: spdnet_datasets.series.tokenizers
   :members:
```

## Polarimetric descriptors (AIR-PolSAR-Seg)

```{eval-rst}
.. automodule:: spdnet_datasets.sar.polsar_descriptors
   :members: imagette_descriptors, intensities, glcm_properties, gabor_kernel, P16, P48, GLCM_BOUNDS, SETTINGS
```
