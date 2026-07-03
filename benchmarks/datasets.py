"""Dataset loaders with on-disk caching under ``benchmarks/data/``. Three datasets,
one per size regime:

  * diabetes    (442 x 10,  regression) -- small; full brute force runs, no estimation.
  * california  (20640 x 8, regression) -- medium; full brute force runs (slow but
    tractable), no estimation.
  * higgs       (11M x 28,  binary)     -- large; brute force is estimated. Also the
    binary classifier used for the scikit-learn PDP / F1 comparison (Table 2), where
    it is subsampled to keep the sklearn baseline tractable.

Each loader returns ``(X, y, task)`` with ``X`` float64 ``(n, F)``, ``y`` 1-D, and
``task`` in {"regression", "binary"}.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)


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
    print(f"  downloading {url} -> {dest} ...")
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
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
# large (brute force estimated) -- also the binary classifier for Table 2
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
    "higgs":      (load_higgs,      "estimate"),
}


def load(name: str, **kwargs):
    return REGISTRY[name][0](**kwargs)
