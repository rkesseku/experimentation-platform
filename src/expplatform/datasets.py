"""Loaders for the two public randomized experiments used in the real-data results.

* **Criteo Uplift Prediction v2.1** (Diemert et al.): 13,979,592 users from incrementality
  tests on display advertising, 12 anonymised pre-treatment features ``f0``..``f11``, a
  randomized ``treatment`` flag (about 85% treated), and the outcomes ``visit``,
  ``conversion`` and ``exposure``. Licence CC BY-NC-SA 4.0.
* **Hillstrom MineThatData e-mail challenge** (2008): 64,000 customers randomized in equal
  thirds to a men's e-mail, a women's e-mail or no e-mail, with pre-period purchase history
  and two-week ``visit``, ``conversion`` and ``spend`` outcomes.

The raw files are not part of the repository. ``scripts/download_data.sh`` fetches them into
``data/raw/``. The Criteo CSV is converted once to a compact Parquet file (float32 features,
int8 flags) so that later steps can read only the columns they need.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CRITEO_FEATURES = [f"f{i}" for i in range(12)]
CRITEO_FLAGS = ["treatment", "conversion", "visit", "exposure"]


def convert_criteo(csv_gz: str | Path, parquet: str | Path, block_rows: int = 1_000_000) -> int:
    """Stream the Criteo CSV into Parquet with compact dtypes. Returns the row count."""
    import pyarrow as pa
    import pyarrow.csv as pcsv
    import pyarrow.parquet as pq

    types = {c: pa.float32() for c in CRITEO_FEATURES} | {c: pa.int8() for c in CRITEO_FLAGS}
    reader = pcsv.open_csv(
        str(csv_gz), read_options=pcsv.ReadOptions(block_size=64 << 20),
        convert_options=pcsv.ConvertOptions(column_types=types))
    writer, n = None, 0
    for batch in reader:
        tbl = pa.Table.from_batches([batch])
        if writer is None:
            writer = pq.ParquetWriter(str(parquet), tbl.schema, compression="zstd")
        writer.write_table(tbl, row_group_size=block_rows)
        n += tbl.num_rows
    if writer is not None:
        writer.close()
    return n


def load_criteo(
    parquet: str | Path, columns: list[str] | None = None, frac: float | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Read selected Criteo columns, optionally keeping a Bernoulli(``frac``) random subsample.

    Sampling is done batch by batch so a small subsample never needs the full table in memory.
    The kept rows are a simple random sample of users, so randomization is preserved.
    """
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(parquet))
    rng = np.random.default_rng(seed)
    parts = []
    for batch in pf.iter_batches(batch_size=1_000_000, columns=columns):
        df = batch.to_pandas()
        if frac is not None and frac < 1:
            df = df[rng.random(len(df)) < frac]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


HILLSTROM_ARMS = {"No E-Mail": "control", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}


def load_hillstrom(csv: str | Path) -> pd.DataFrame:
    """Read the Hillstrom CSV and add model-ready columns.

    Adds ``variant`` (control / mens / womens), one-hot ``channel`` and ``zip_code`` dummies
    and ``unit_id``. ``history`` (dollars spent in the past year) and ``recency`` (months since
    last purchase) are measured before randomization and serve as CUPED covariates.
    """
    df = pd.read_csv(csv)
    df["variant"] = df["segment"].map(HILLSTROM_ARMS)
    if df["variant"].isna().any():
        raise ValueError("unexpected segment labels in the Hillstrom file")
    dummies = pd.get_dummies(df[["channel", "zip_code"]], dtype=float)
    dummies.columns = [c.lower().replace(" ", "_").replace("-", "_") for c in dummies.columns]
    df = pd.concat([df, dummies], axis=1)
    df["unit_id"] = np.arange(len(df))
    return df


def hillstrom_features(df: pd.DataFrame) -> list[str]:
    """Pre-treatment feature columns of a frame returned by :func:`load_hillstrom`."""
    base = ["recency", "history", "mens", "womens", "newbie"]
    return base + [c for c in df.columns if c.startswith(("channel_", "zip_code_"))]
