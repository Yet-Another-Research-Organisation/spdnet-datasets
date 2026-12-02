"""Sphinx directive ``series-table``: covariance-series modes read from the registry.

The rows come from :data:`spdnet_datasets.series.SERIES_MODES`, so the tables cannot drift
from the code. ``S``, ``p`` and ``n_t`` are those of a typical sample (the mode's
``example_shape``, every observation valid); *Overlap* is the share of a token window
shared with the next one, per cut axis (:meth:`~spdnet_datasets.series.SeriesMode.overlap`),
the axes named as in the diagrams (``doc/tools/series_layout.py``: ``Nx``, ``Ny``, ``T``,
``C``, ``J``)::

    ```{series-table} esc50
    ```

    ```{series-table}
    :family: vision
    ```

With a dataset name: the modes of that dataset. Without one: every dataset, restricted to one
``family`` (``temporal`` or ``vision``), each dataset linked to its series page (``doc/series/<page>.md``).
"""

from __future__ import annotations

import sys
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import series_layout  # noqa: E402  (axis names shared with the diagrams)

PAGES = {"uav": "uav_hsi_crop"}  # registry name -> page, when they differ
FAMILY = {"temporal": "time series", "vision": "vision tokens"}


def _value(v):
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, dict):
        return f"{len(v)} groups"
    if isinstance(v, tuple | list):
        return "(" + ", ".join(_value(x) for x in v) + ")"
    return str(v)


def _defaults(mode):
    return ", ".join(f"{k}={_value(v)}" for k, v in mode.defaults.items()
                     if v is not None and not (k == "cover" and v is True)) or "--"


def _row(name, mode):
    from spdnet_datasets.series.modes import format_overlap

    S, p, n_t = mode.nominal()
    ratio = f"{n_t / p:.1f}" + (" †" if mode.allow_small_n else "")
    overlap = {series_layout.display(name, a): v for a, v in mode.overlap().items()}
    s_text = f"≤ {S} ‡" if (name, mode.name) in series_layout.DATA_CUT else str(S)
    return [s_text, str(p), f"{n_t:,}".replace(",", "\u202f"), ratio,
            format_overlap(overlap), _defaults(mode)]


NOTE = ("† below 2: a documented derogation (R23 large p), Ledoit-Wolf and "
        "`allow_small_n=True` by default.")
NOTE_DATA = ("‡ upper bound: the windows depend on the sample (only those entirely inside "
             "the object are kept); measured S on the dataset's series page.")


class SeriesTable(SphinxDirective):
    optional_arguments = 1
    has_content = False
    option_spec = {"family": directives.unchanged}

    def run(self) -> list[nodes.Node]:
        from spdnet_datasets.series import SERIES_MODES

        lines = []
        if self.arguments:
            name = self.arguments[0].strip()
            modes = list(SERIES_MODES[name].values())
            lines += ["| Mode | Family | S | p | n_t | n_t / p | Overlap | Defaults |",
                      "|---|---|---|---|---|---|---|---|"]
            for i, mode in enumerate(modes):
                label = f"`{mode.name}`" + (" (default)" if i == 0 else "")
                lines.append("| " + " | ".join([label, FAMILY[mode.family], *_row(name, mode)]) + " |")
            lines.append("")
            for mode in modes:  # what a token is, estimator and typical sample
                shape = " × ".join(f"{series_layout.display(name, a)} {n}"
                                   for a, n in zip(mode.axes, mode.example_shape, strict=True))
                est = mode.estimator.replace("ledoit_wolf", "Ledoit-Wolf").replace("scm", "SCM")
                lines += [f"`{mode.name}`", f": {mode.description}. Estimator {est}; typical "
                          f"sample {shape}.", ""]
        else:
            family = self.options.get("family", "temporal")
            lines += ["| Dataset | Mode | S | p | n_t | n_t / p | Overlap | Defaults |",
                      "|---|---|---|---|---|---|---|---|"]
            for name, modes in SERIES_MODES.items():
                for i, mode in enumerate(modes.values()):
                    if mode.family != family:
                        continue
                    page = PAGES.get(name, name)
                    label = f"`{mode.name}`" + (" (default)" if i == 0 else "")
                    lines.append("| " + " | ".join([f"{{doc}}`{name} <{page}>`", label,
                                                    *_row(name, mode)]) + " |")
        if any("†" in line for line in lines):
            lines += ["", NOTE]
        if any("‡" in line for line in lines):
            lines += ["", NOTE_DATA]
        container = nodes.container(classes=["series-table"])
        self.state.nested_parse(StringList(lines, source="series-table"), self.content_offset,
                                container)
        return [container]


def setup(app):
    # import the registry (and pandas through it) now, before autodoc mocks pyarrow: the
    # series pages are read after the API reference, and pandas fails on a mocked pyarrow
    import spdnet_datasets.series  # noqa: F401

    app.add_directive("series-table", SeriesTable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
