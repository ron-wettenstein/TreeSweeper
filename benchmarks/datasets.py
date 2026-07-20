"""Dataset loaders with on-disk caching under ``benchmarks/data/``. Four datasets,
one per size regime, split evenly between regression and binary classification:

  * breast_cancer (569 x 30,    binary)     -- small; EFPI brute force + sklearn PDP
    both always run in full, no estimation.
  * california    (20640 x 8,   regression) -- medium; sklearn PDP always runs, but the
    EFPI brute force is ~4.7h so it is estimated unless --run_slow_naive_approaches.
  * miniboone     (130064 x 50, binary)     -- large-ish; EFPI brute force is always
    estimated, sklearn PDP is skipped unless --run_slow_naive_approaches. A standard
    all-numerical particle-ID benchmark, filling the 100K-300K gap.
  * yearmsd       (<=300000 x 90, regression) -- large-ish; EFPI brute force is always
    estimated, sklearn PDP is skipped unless --run_slow_naive_approaches. The
    all-numerical Million Song year-prediction task, capped to the 100K-300K tier.

See ``REGISTRY`` below for the exact per-dataset ``(naive_efpi_mode, pdp_mode)``.

Each loader returns ``(X, y, task)`` with ``X`` float64 ``(n, F)``, ``y`` 1-D, and
``task`` in {"regression", "binary"}.
"""
from __future__ import annotations

import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)


@contextmanager
def _announce_download(what: str):
    """Print a clear start/end banner around a (one-time) dataset download, so it is
    obvious the download runs *before* the benchmark itself. Only entered on a cache
    miss, so cached runs stay silent."""
    print(f"[download] START  {what} -- fetching before the benchmark run ...", flush=True)
    t0 = time.perf_counter()
    yield
    print(f"[download] DONE   {what} -- {time.perf_counter() - t0:.1f}s", flush=True)


def _cache_npz(key: str, build):
    """Return (X, y) from ``data/<key>.npz``, building + caching on first use."""
    path = DATA_DIR / f"{key}.npz"
    if path.exists():
        d = np.load(path)
        return d["X"], d["y"]
    X, y = build()
    X = np.ascontiguousarray(X, dtype=np.float64)
    y = np.asarray(y)
    np.savez_compressed(path, X=X, y=y)
    return X, y


def _download(url: str, dest: Path):
    import requests
    if dest.exists():
        return dest
    with _announce_download(f"{dest.name} from {url}"):
        with requests.get(url, stream=True, timeout=180) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        size_mb = dest.stat().st_size / 1e6
        print(f"           wrote {dest} ({size_mb:.0f} MB)", flush=True)
    return dest


# --------------------------------------------------------------------------- #
# small / medium (full brute force runnable -> no estimation)
# --------------------------------------------------------------------------- #
def load_breast_cancer():
    from sklearn.datasets import load_breast_cancer as _l
    d = _l()
    return d.data.astype(np.float64), d.target.astype(np.int64), "binary"


def load_california():
    def build():
        from sklearn.datasets import fetch_california_housing
        d = fetch_california_housing()
        return d.data, d.target
    X, y = _cache_npz("california", build)
    return X, y.astype(np.float64), "regression"


# --------------------------------------------------------------------------- #
# large-ish (brute force estimated) -- the 100K-300K tier
# --------------------------------------------------------------------------- #
def load_miniboone():
    """MiniBooNE particle identification: 130064 x 50, binary classification.
    All-numerical (no categorical), fetched from OpenML (data_id 41150) and cached.
    Label ``signal`` is mapped to 1 (signal) / 0 (background)."""
    def build():
        from sklearn.datasets import fetch_openml
        with _announce_download("MiniBooNE from OpenML (data_id=41150)"):
            d = fetch_openml(data_id=41150, as_frame=False, parser="liac-arff")
        X = np.asarray(d.data, dtype=np.float64)
        y_raw = np.asarray(d.target)
        # target is categorical ("True"/"False" or similar); positive class -> 1
        positive = np.unique(y_raw)[-1]  # "True" sorts after "False"
        y = (y_raw == positive).astype(np.int64)
        return X, y
    X, y = _cache_npz("miniboone", build)
    return X, y.astype(np.int64), "binary"


def load_yearmsd(max_rows: int | None = 300_000):
    """YearPredictionMSD: 515345 x 90 regression (predict a song's release year,
    1922-2011, from 90 timbre averages/covariances). All-numerical. Downloaded from
    UCI and cached; capped to the first ``max_rows`` rows (default 300000) to sit in
    the 100K-300K tier. Column 0 is the year label; columns 1: are the features."""
    key = f"yearmsd_{max_rows if max_rows else 'full'}"

    def build():
        import pandas as pd
        zpath = _download(
            "https://archive.ics.uci.edu/static/public/203/yearpredictionmsd.zip",
            DATA_DIR / "yearmsd.zip",
        )
        with zipfile.ZipFile(zpath) as z:
            txt = [n for n in z.namelist() if n.lower().endswith(".txt")][0]
            with z.open(txt) as fh:
                df = pd.read_csv(fh, header=None, nrows=max_rows)
        arr = df.to_numpy()
        return arr[:, 1:], arr[:, 0]

    X, y = _cache_npz(key, build)
    return X, y.astype(np.float64), "regression"


# name -> (loader, naive_efpi_mode, pdp_mode)
#
# naive_efpi_mode (Table 1's brute-force baseline):
#   "run"      -- always run the exact O(n^2) brute force (small enough).
#   "slow"     -- run it only under --run_slow_naive_approaches (feasible but ~hours);
#                 otherwise report the cost-counting lower-bound estimate.
#   "estimate" -- never run (infeasible at this n); always report the estimate.
#
# pdp_mode (Table 3's scikit-learn brute-force full PDP):
#   "run"      -- always run the real sklearn brute-force PDP (fast enough here).
#   "slow"     -- run it only under --run_slow_naive_approaches; otherwise skip it
#                 (v1/v2/woodelf are always measured regardless).
REGISTRY = {
    "breast_cancer": (load_breast_cancer, "run",      "run"),
    "california":    (load_california,    "slow",     "run"),
    "miniboone":     (load_miniboone,     "estimate", "slow"),
    "yearmsd":       (load_yearmsd,       "estimate", "slow"),
}


def naive_efpi_mode(name: str) -> str:
    return REGISTRY[name][1]


def pdp_mode(name: str) -> str:
    return REGISTRY[name][2]


def load(name: str, **kwargs):
    return REGISTRY[name][0](**kwargs)
