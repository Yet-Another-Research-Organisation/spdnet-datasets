"""Measure the covariance series of one mode on the real data and append the record to
``stats.jsonl`` (read by ``write_sections.py`` and ``measured_table.py``)::

    PYTHONPATH=src python doc/tools/series_stats/measure_series.py esc50 temporal \\
        --loader-cache <dir> --token-cache <dir> [--loader-kw data_dir=<path>] [--variant TEXT]

The record is :meth:`CovarianceSeries.describe` plus the sample count, the scale, whether a
second build from the cache gives the same tokens, the estimator, the run time and the month
(``measured``). Run it on a machine that holds the data (3 threads, ``nice``).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from spdnet_datasets.series import CovarianceSeries

HERE = Path(__file__).resolve().parent


def _value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dataset")
    parser.add_argument("mode")
    parser.add_argument("--loader-cache", required=True, help="cache_dir of the loader")
    parser.add_argument("--token-cache", required=True, help="cache_dir of the series")
    parser.add_argument("--loader-kw", action="append", default=[], metavar="KEY=VALUE",
                        help="extra loader argument (value parsed as JSON when it can be)")
    parser.add_argument("--variant", help="label of a non-default measurement")
    parser.add_argument("--out", default=str(HERE / "stats.jsonl"))
    args = parser.parse_args(argv)
    lk = dict(kv.split("=", 1) for kv in args.loader_kw)
    lk = {k: _value(v) for k, v in lk.items()}

    def make():
        return CovarianceSeries(args.dataset, args.mode,
                                loader_kwargs={"cache_dir": args.loader_cache, "verbose": False,
                                               **lk},
                                cache_dir=args.token_cache, verbose=False)

    t0 = time.time()
    s = make()
    d = {"dataset": args.dataset, "mode": args.mode, **s.describe()}
    again = make()
    same = (again.cache_path == s.cache_path
            and np.array_equal(again[0][0][0].numpy(), s[0][0][0].numpy()))
    d.update(n_samples=len(s), scale=s.scale, reproducible=bool(same), estimator=s.estimator,
             seconds=round(time.time() - t0), measured=time.strftime("%Y-%m"))
    if args.variant:
        d["variant"] = args.variant
    if lk:
        d["loader_kwargs"] = lk
    with open(args.out, "a") as f:
        f.write(json.dumps(d, default=str) + "\n")
    print(json.dumps(d, default=str))


if __name__ == "__main__":
    main()
