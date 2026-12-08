"""Load the three measured libraries with within-library WT normalization."""

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import torch
from proteingen.data import ProteinDataset

from .constants import DATA_DIR


def load_data(
    *,
    singles: bool,
    combis: bool,
    guided: bool,
    targets: Sequence[str] = ("activity", "expression"),
) -> ProteinDataset:
    """Combine selected libraries into a ProteinDataset, keeping WT.

    The required flags select singles, combis (redesigned), and guided.
    ``targets`` selects
    activity and/or expression, in the requested order. Labels have shape (N,)
    for one target or (N, K) for multiple targets. Shared sequences across
    libraries remain separate observations after within-library normalization.
    """
    libraries = {"singles": singles, "combis": combis, "guided": guided}
    if not any(libraries.values()):
        raise ValueError("Select at least one library")
    columns = {"activity": "activity_wt", "expression": "concentration_wt"}
    if not targets or any(target not in columns for target in targets):
        raise ValueError("targets must contain activity and/or expression")
    target_columns = [columns[target] for target in targets]
    wild_type = _wild_type()
    frames = [
        _load_library(DATA_DIR / f"{name}.csv", wild_type).select(
            "variant", *target_columns
        )
        for name, enabled in libraries.items()
        if enabled
    ]
    data = pl.concat(frames)
    labels = torch.tensor(data.select(target_columns).to_numpy(), dtype=torch.float64)
    return ProteinDataset(
        sequences=data["variant"].to_list(),
        labels=labels[:, 0] if len(targets) == 1 else labels,
    )


def load_tables() -> dict[str, pl.DataFrame]:
    """Return singles, combis, and guided frames keyed by library name.

    Rates below zero are clipped to zero. WT means come from each library's own
    WT rows. Measurements are normalized first, then averaged per sequence.
    """
    wild_type = _wild_type()
    return {
        name: _load_library(DATA_DIR / f"{name}.csv", wild_type)
        for name in ("singles", "combis", "guided")
    }


def _wild_type() -> str:
    lines = (DATA_DIR / "wt.fasta").read_text().splitlines()
    return "".join(line.strip() for line in lines if not line.startswith(">"))


def _load_library(path: Path, wild_type: str) -> pl.DataFrame:
    raw = pl.read_csv(path, schema_overrides={"variant": pl.String})
    required = {"variant", "rate", "concentration"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    if raw.filter(pl.col("rate").is_null() | pl.col("concentration").is_null()).height:
        raise ValueError(f"{path} contains missing measurements")
    if raw.filter(pl.col("concentration") <= 0).height:
        raise ValueError(f"{path} contains nonpositive concentrations")

    # Negative fitted slopes represent no detectable rate. Keep their rows in
    # the replicate mean, with rate and specific activity set to zero.
    raw = raw.with_columns(pl.col("rate").clip(lower_bound=0).alias("rate"))

    wt_rows = raw.filter(pl.col("variant") == wild_type)
    if wt_rows.is_empty():
        raise ValueError(f"{path} has no wild-type measurements")
    wt_rate = wt_rows["rate"].mean()
    wt_concentration = wt_rows["concentration"].mean()
    wt_activity = wt_rows.select(
        (pl.col("rate") / pl.col("concentration")).mean()
    ).item()
    if (
        wt_rate is None
        or wt_rate <= 0
        or wt_concentration is None
        or wt_concentration <= 0
        or wt_activity is None
        or wt_activity <= 0
    ):
        raise ValueError(f"{path} has an invalid wild-type reference")

    normalized = raw.with_columns(
        (pl.col("rate") / wt_rate).alias("rate_wt"),
        (pl.col("concentration") / wt_concentration).alias("concentration_wt"),
        ((pl.col("rate") / pl.col("concentration")) / wt_activity).alias("activity_wt"),
    )

    # Only combis has a model column; singles and guided use this loader without it.
    if "model" in normalized.columns:
        normalized = normalized.with_columns(
            pl.when(pl.col("variant") == wild_type)
            .then(pl.lit("WT"))
            .otherwise(pl.col("model"))
            .alias("model")
        )
        conflicts = (
            normalized.group_by("variant")
            .agg(pl.col("model").n_unique().alias("n_models"))
            .filter(pl.col("n_models") > 1)
        )
        if not conflicts.is_empty():
            raise ValueError(
                f"{path} has {len(conflicts)} sequences with conflicting model labels"
            )

    expressions = [
        pl.col("rate_wt").mean(),
        pl.col("concentration_wt").mean(),
        pl.col("activity_wt").mean(),
        pl.len().alias("n_replicates"),
    ]
    if "model" in normalized.columns:
        expressions.append(pl.col("model").first())

    return (
        normalized.group_by("variant", maintain_order=True)
        .agg(expressions)
        .with_columns((pl.col("variant") == wild_type).alias("is_wt"))
    )
