"""Central project paths.

Keeping paths in one module prevents scripts and notebooks from drifting into
slightly different directory assumptions.
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
METADATA_DIR = DATA_DIR / "metadata"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_TABLES_DIR = REPORTS_DIR / "tables"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

DS1_TSV = RAW_DIR / "ICPSR_34921" / "DS0001" / "34921-0001-Data.tsv"
DS14_TSV = RAW_DIR / "ICPSR_34921" / "DS0014" / "34921-0014-Data.tsv"

MERGED_DATASET = PROCESSED_DIR / "nshap_ds1_ds14_merged_sleep_loneliness.csv"
PRIMARY_FEATURE_MATRIX = PROCESSED_DIR / "model_input_primary_sleep.csv"
EXPANDED_FEATURE_MATRIX = PROCESSED_DIR / "model_input_expanded_sleep.csv"

EXPERIMENT_PROTOCOL = CONFIG_DIR / "experiment_protocol_v1.json"


def ensure_project_dirs() -> None:
    """Create generated-output directories used by the pipeline."""

    for path in [METADATA_DIR, PROCESSED_DIR, REPORT_TABLES_DIR, EXPERIMENTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)

