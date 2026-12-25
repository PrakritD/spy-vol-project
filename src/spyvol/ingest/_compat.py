"""Compatibility helpers allowing `ingest` modules to run both inside the
monorepo (using `quantcore`) and in a standalone checkout.
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import requests

FRED_GRAPH_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

try:
    from quantcore.data.credentials import MissingCredential, require_env
except ImportError:  # pragma: no cover - standalone fallback

    class MissingCredential(RuntimeError):
        """Raised when a required environment credential is unset or empty."""

    def require_env(var: str, hint: str) -> str:
        """Return ``os.environ[var]``, or raise :class:`MissingCredential`."""
        value = os.environ.get(var)
        if not value:
            raise MissingCredential(f"{var} is not set. {hint}")
        return value


try:
    from quantcore.data.hashing import sha256_file
except ImportError:  # pragma: no cover - standalone fallback

    def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
        """Return the hex SHA-256 digest of ``path``, read in fixed chunks."""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
        return h.hexdigest()


try:
    from quantcore.data.adapters import fred as _quantcore_fred
except ImportError:  # pragma: no cover - standalone fallback
    _quantcore_fred = None


def fetch_fred(
    series_id: str,
    start: str,
    end: str | None = None,
    timeout: int = 30,
) -> pd.Series:
    """Fetch a public FRED CSV series over HTTP and slice it to ``[start, end]``."""
    if _quantcore_fred is not None:
        return _quantcore_fred.fetch(series_id, start, end, timeout=timeout)
    resp = requests.get(
        FRED_GRAPH_URL,
        params={"id": series_id},
        headers={"User-Agent": "spyvol/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    df = pd.read_csv(
        io.StringIO(resp.text),
        index_col=0,
        parse_dates=True,
        header=None,
        skiprows=1,
        names=["DATE", series_id],
        na_values=".",
    )
    s = df[series_id].astype(float)
    return s.loc[start:end] if end else s.loc[start:]
