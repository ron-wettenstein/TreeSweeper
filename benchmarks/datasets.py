"""Dataset loaders with on-disk caching under ``benchmarks/data/``. Five datasets,
one per size regime:

  * diabetes    (442 x 10,    regression) -- small; full brute force runs, no estimation.
  * california  (20640 x 8,   regression) -- medium; full brute force runs (slow but
    tractable), no estimation.
  * miniboone   (130064 x 50, binary)     -- large-ish; brute force is estimated. A
    standard all-numerical particle-ID benchmark, filling the 100K-300K gap.
  * yearmsd     (<=300000 x 90, regression) -- large-ish; brute force is estimated. The
    all-numerical Million Song year-prediction task, capped to the 100K-300K tier.
  * higgs       (11M x 28,    binary)     -- very large; brute force is estimated. Also
    the binary classifier used for the scikit-learn PDP / F1 comparison (Table 2),
    where it is subsampled to keep the sklearn baseline tractable.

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
def load_diabetes():
    from sklearn.datasets import load_diabetes as _l
    d = _l()
    return d.data.astype(np.float64), d.target.astype(np.float64), "regression"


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


# --------------------------------------------------------------------------- #
# very large (brute force estimated) -- also the binary classifier for Table 2
# --------------------------------------------------------------------------- #
def load_higgs(max_rows: int | None = None):
    """HIGGS: up to 11,000,000 x 28, binary classification (col 0 is the label).
    ~2.6 GB download. ``max_rows`` caps the read (used for the sklearn comparison)."""
    key = f"higgs_{max_rows if max_rows else 'full'}"

    def build():
        import pandas as pd
        zpath = _download(
            "https://archive.ics.uci.edu/static/public/280/higgs.zip",
            DATA_DIR / "higgs.zip",
        )
        with zipfile.ZipFile(zpath) as z:
            gz = [n for n in z.namelist() if n.lower().endswith(".gz")][0]
            with z.open(gz) as fh:
                df = pd.read_csv(fh, header=None, compression="gzip", nrows=max_rows)
        arr = df.to_numpy()
        return arr[:, 1:], arr[:, 0]

    X, y = _cache_npz(key, build)
    return X, y.astype(np.int64), "binary"


# name -> (loader, tier); tier: "exact" => run full brute force, "estimate" => extrapolate
REGISTRY = {
    "diabetes":   (load_diabetes,   "exact"),
    "california": (load_california, "exact"),
    "miniboone":  (load_miniboone,  "estimate"),
    "yearmsd":    (load_yearmsd,    "estimate"),
    "higgs":      (load_higgs,      "estimate"),
}


def load(name: str, **kwargs):
    return REGISTRY[name][0](**kwargs)
