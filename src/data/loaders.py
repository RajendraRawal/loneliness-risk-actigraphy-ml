"""Data loading helpers for NSHAP DS1/DS14 and modelling artefacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.paths import DS1_TSV, DS14_TSV, EXPERIMENT_PROTOCOL, MERGED_DATASET


def load_experiment_protocol(path: Path = EXPERIMENT_PROTOCOL) -> dict[str, Any]:
    """Load the machine-readable methodology protocol."""

    if not path.exists():
        raise FileNotFoundError(f"Experiment protocol not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_tsv(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read an ICPSR TSV file with stable defaults."""

    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return pd.read_csv(path, sep="\t", usecols=usecols, low_memory=False)


def load_ds1(usecols: list[str] | None = None) -> pd.DataFrame:
    """Load NSHAP Round 2 DS1 Core Survey."""

    return read_tsv(DS1_TSV, usecols=usecols)


def load_ds14(usecols: list[str] | None = None) -> pd.DataFrame:
    """Load NSHAP Round 2 DS14 Sleep Statistics."""

    return read_tsv(DS14_TSV, usecols=usecols)


def load_merged_dataset(path: Path = MERGED_DATASET) -> pd.DataFrame:
    """Load the participant-level DS1/DS14 merged dataset."""

    if not path.exists():
        raise FileNotFoundError(
            f"Merged dataset not found: {path}. Run src/data/build_data_dictionaries_and_merge.py first."
        )
    return pd.read_csv(path, low_memory=False)


def load_analysis_dataset(protocol: dict[str, Any] | None = None) -> pd.DataFrame:
    """Load the configured complete-case analysis dataset."""

    protocol = protocol or load_experiment_protocol()
    df = load_merged_dataset()
    target_complete_col = "target_items_complete"
    if target_complete_col not in df.columns:
        raise ValueError(f"Expected column missing from merged dataset: {target_complete_col}")

    df = df[df[target_complete_col] == 1].copy()
    expected_n = int(protocol["dataset"]["expected_n"])
    if len(df) != expected_n:
        raise ValueError(f"Expected {expected_n} complete target rows, found {len(df)}")

    return df

