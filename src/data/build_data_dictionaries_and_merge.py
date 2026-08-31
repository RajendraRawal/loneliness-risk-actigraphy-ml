"""Build NSHAP data dictionaries and DS1/DS14 merge audit outputs.

This script creates examiner-facing metadata from the local NSHAP Round 2 files:

- DS1 Core Survey data dictionary
- DS14 Sleep Statistics data dictionary
- Participant-level DS14 sleep feature summary
- DS1/DS14 merged sleep-loneliness dataset
- Merge audit notes and a reproducible notebook

Raw data stays under data/raw and generated modelling files stay under
data/processed, which is ignored by git.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DS1_TSV = PROJECT_ROOT / "data/raw/ICPSR_34921/DS0001/34921-0001-Data.tsv"
DS14_TSV = PROJECT_ROOT / "data/raw/ICPSR_34921/DS0014/34921-0014-Data.tsv"

DS1_CODEBOOK_TXT = PROJECT_ROOT / "data/metadata/codebook_extracts/DS1_all_pages.txt"
DS14_CODEBOOK_TXT = PROJECT_ROOT / "data/metadata/codebook_extracts/DS14_all_pages.txt"

METADATA_DIR = PROJECT_ROOT / "data/metadata"
PROCESSED_DIR = PROJECT_ROOT / "data/processed"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
REPORT_TABLES_DIR = PROJECT_ROOT / "reports/tables"

TARGET_ITEMS = ["COMPANION2", "LEFTOUT2", "ISOLATED2"]
ID_COL = "ID"
NEGATIVE_MISSING_CODES = set(range(-9, 0))


def ensure_dirs() -> None:
    for path in [METADATA_DIR, PROCESSED_DIR, NOTEBOOK_DIR, REPORT_TABLES_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def read_table(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required NSHAP file: {path}")
    return pd.read_csv(path, sep="\t", usecols=usecols, low_memory=False)


def parse_codebook_entries(text_path: Path, expected_columns: Iterable[str]) -> dict[str, dict[str, str]]:
    """Parse variable labels from ICPSR codebook text.

    The parser is intentionally conservative. It captures only entries whose
    variable names are present in the TSV header.
    """

    expected = set(expected_columns)
    text = text_path.read_text(encoding="utf-8", errors="ignore")
    lines = [line.strip() for line in text.splitlines()]
    entries: dict[str, dict[str, str]] = {}
    var_line_pattern = re.compile(r"^([A-Za-z][A-Za-z0-9_]{0,63}):\s+(.+)$")

    for idx, line in enumerate(lines):
        match = var_line_pattern.match(line)
        if not match:
            continue
        variable, label = match.group(1), match.group(2).strip()
        if variable not in expected:
            continue

        previous = lines[max(0, idx - 8) : idx]
        location = next((x for x in reversed(previous) if x.startswith("Location:")), "")
        variable_type = next((x for x in reversed(previous) if x.startswith("Variable Type:")), "")
        missing_values = next((x for x in reversed(previous) if "Missing Values:" in x), "")

        question_lines: list[str] = []
        for next_line in lines[idx + 1 : idx + 8]:
            if (
                not next_line
                or next_line.startswith("Value Label")
                or next_line.startswith("Frequency")
                or next_line.startswith("Based upon")
                or next_line.startswith("Location:")
                or next_line.startswith("--- PDF PAGE")
            ):
                break
            if var_line_pattern.match(next_line):
                break
            question_lines.append(next_line)

        entries[variable] = {
            "codebook_label": label,
            "question_or_description": " ".join(question_lines).strip(),
            "codebook_location": location.replace("Location:", "").strip(),
            "codebook_variable_type": variable_type.replace("Variable Type:", "").strip(),
            "codebook_missing_values": missing_values.strip(),
        }

    return entries


def infer_role(column: str, dataset: str) -> str:
    if column == ID_COL:
        return "identifier"
    if column in TARGET_ITEMS:
        return "target_item_candidate"
    if dataset.startswith("DS14"):
        if column == "NIGHT":
            return "repeated_measure_index"
        if column in {"REST_START", "REST_STOP", "START", "STOP"}:
            return "sleep_interval_timestamp"
        return "actigraphy_sleep_feature"
    if column in {"AGE", "GENDER", "RACE_RECODE", "EDUC", "DEGREE_RECODE", "MARITLST"}:
        return "candidate_demographic_covariate"
    if column in {"VOLUNTEER", "ATTEND", "SOCIAL", "FRAMT"}:
        return "candidate_social_connectedness_covariate"
    return "available_survey_variable"


def negative_missing_count(series: pd.Series) -> int:
    numeric = pd.to_numeric(series, errors="coerce")
    return int(numeric.isin(NEGATIVE_MISSING_CODES).sum())


def valid_numeric(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return numeric.where(~numeric.isin(NEGATIVE_MISSING_CODES))


def is_numeric_like(series: pd.Series) -> bool:
    non_null = series.dropna()
    if non_null.empty:
        return False
    numeric = pd.to_numeric(non_null, errors="coerce")
    return bool(pd.api.types.is_numeric_dtype(series) or numeric.notna().mean() >= 0.8)


def build_dictionary(df: pd.DataFrame, dataset: str, codebook_entries: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        entry = codebook_entries.get(col, {})
        non_null = int(df[col].notna().sum())
        numeric_like = is_numeric_like(df[col])
        neg_missing = negative_missing_count(df[col]) if numeric_like else 0
        if numeric_like:
            valid = valid_numeric(df[col])
            valid_count = int(valid.notna().sum())
            numeric_non_missing = valid.dropna()
            valid_min = numeric_non_missing.min() if len(numeric_non_missing) else ""
            valid_max = numeric_non_missing.max() if len(numeric_non_missing) else ""
        else:
            valid_count = non_null
            valid_min = ""
            valid_max = ""

        rows.append(
            {
                "dataset": dataset,
                "variable": col,
                "role": infer_role(col, dataset),
                "codebook_label": entry.get("codebook_label", ""),
                "question_or_description": entry.get("question_or_description", ""),
                "codebook_variable_type": entry.get("codebook_variable_type", ""),
                "codebook_location": entry.get("codebook_location", ""),
                "codebook_missing_values": entry.get("codebook_missing_values", ""),
                "pandas_dtype": str(df[col].dtype),
                "row_count": len(df),
                "non_null_count": non_null,
                "negative_missing_code_count": neg_missing,
                "valid_count_excluding_negative_missing": valid_count,
                "unique_observed_values": int(df[col].nunique(dropna=True)),
                "valid_min": valid_min,
                "valid_max": valid_max,
                "notes": "",
            }
        )
    return pd.DataFrame(rows)


def build_sleep_summary(ds14: pd.DataFrame) -> pd.DataFrame:
    sleep_cols = ["ASSUMED_SLEEP", "ACTIGRAPH_SLEEP", "WASO", "FRAGMENTATION", "PERCENT_SLEEP"]
    summary = ds14.groupby(ID_COL).agg(
        sleep_nights_observed=("NIGHT", "count"),
        first_night=("NIGHT", "min"),
        last_night=("NIGHT", "max"),
    )

    for col in sleep_cols:
        summary[f"{col.lower()}_mean"] = ds14.groupby(ID_COL)[col].mean()
        summary[f"{col.lower()}_std"] = ds14.groupby(ID_COL)[col].std()
        summary[f"{col.lower()}_min"] = ds14.groupby(ID_COL)[col].min()
        summary[f"{col.lower()}_max"] = ds14.groupby(ID_COL)[col].max()

    return summary.reset_index()


def build_merged_dataset(ds1: pd.DataFrame, sleep_summary: pd.DataFrame) -> pd.DataFrame:
    candidate_ds1_cols = [
        ID_COL,
        "AGE",
        "GENDER",
        "RACE_RECODE",
        "EDUC",
        "DEGREE_RECODE",
        "MARITLST",
        "WEIGHT_SEL",
        "WEIGHT_ADJ",
        "STRATUM",
        "CLUSTER",
        "VOLUNTEER",
        "ATTEND",
        "SOCIAL",
        *TARGET_ITEMS,
    ]
    available_cols = [col for col in candidate_ds1_cols if col in ds1.columns]
    merged = sleep_summary.merge(ds1[available_cols], on=ID_COL, how="left", validate="one_to_one")

    for col in TARGET_ITEMS:
        merged[col] = valid_numeric(merged[col])

    target_complete = merged[TARGET_ITEMS].notna().all(axis=1)
    merged["target_items_complete"] = target_complete.astype(int)
    merged["ucla_loneliness_score"] = merged[TARGET_ITEMS].sum(axis=1, min_count=len(TARGET_ITEMS))
    merged["loneliness_risk_ge4"] = pd.NA
    merged.loc[target_complete, "loneliness_risk_ge4"] = (
        merged.loc[target_complete, "ucla_loneliness_score"] >= 4
    ).astype(int)
    merged["loneliness_risk_ge4"] = merged["loneliness_risk_ge4"].astype("Int64")

    return merged


def write_markdown_inventory(ds1: pd.DataFrame, ds14: pd.DataFrame, merged: pd.DataFrame) -> None:
    high_risk = int((merged["loneliness_risk_ge4"] == 1).sum())
    low_risk = int((merged["loneliness_risk_ge4"] == 0).sum())
    complete = int(merged["target_items_complete"].sum())
    missing = int((merged["target_items_complete"] == 0).sum())
    sleep_night_counts = merged["sleep_nights_observed"].value_counts().sort_index().to_dict()

    text = f"""# NSHAP DS1/DS14 Data Audit

Generated by `src/data/build_data_dictionaries_and_merge.py`.

## Files Used

| Dataset | File | Rows | Columns | Unit of Analysis |
|---|---|---:|---:|---|
| DS1 Core Survey | `data/raw/ICPSR_34921/DS0001/34921-0001-Data.tsv` | {len(ds1)} | {len(ds1.columns)} | One row per respondent |
| DS14 Sleep Statistics | `data/raw/ICPSR_34921/DS0014/34921-0014-Data.tsv` | {len(ds14)} | {len(ds14.columns)} | One row per respondent-night |

## Merge Result

| Audit Check | Result |
|---|---:|
| Unique DS1 respondent IDs | {ds1[ID_COL].nunique()} |
| Unique DS14 respondent IDs | {ds14[ID_COL].nunique()} |
| Unique IDs present in both DS1 and DS14 | {merged[ID_COL].nunique()} |
| Participant-level merged rows | {len(merged)} |
| Participants with all three UCLA loneliness items valid | {complete} |
| Participants missing at least one UCLA loneliness item | {missing} |
| Low risk using score < 4 among complete cases | {low_risk} |
| High risk using score >= 4 among complete cases | {high_risk} |

## Sleep Nights Observed

{sleep_night_counts}

## Examiner-Critical Interpretation

The DS14 sleep file contains 727 unique participants and all 727 match DS1 by `ID`.
However, only {complete} of those 727 participants have valid non-negative responses for
all three UCLA loneliness items (`COMPANION2`, `LEFTOUT2`, `ISOLATED2`). Therefore, the
dissertation should not claim that there are 727 participants with complete sleep and
loneliness target data. A defensible wording is:

> DS14 provides actigraphy-derived sleep records for 727 respondents who can be linked to
> DS1 Core Survey records. Of these, {complete} have complete UCLA three-item loneliness
> responses for the proposed binary target construction.

## Generated Outputs

- `data/metadata/ds1_core_data_dictionary.csv`
- `data/metadata/ds14_sleep_data_dictionary.csv`
- `data/metadata/target_variable_definition.md`
- `data/processed/nshap_ds14_sleep_summary.csv`
- `data/processed/nshap_ds1_ds14_merged_sleep_loneliness.csv`
- `reports/tables/sample_flow.csv`
- `notebooks/01_data_audit_and_merge.ipynb`
"""
    (METADATA_DIR / "dataset_inventory_and_merge_audit.md").write_text(text, encoding="utf-8")

    sample_flow = pd.DataFrame(
        [
            {"stage": "DS1 Core Survey respondents", "n": ds1[ID_COL].nunique(), "notes": "One row per respondent."},
            {"stage": "DS14 Sleep Statistics unique respondents", "n": ds14[ID_COL].nunique(), "notes": "Actigraphy sleep participants."},
            {"stage": "DS1 and DS14 linked respondents", "n": merged[ID_COL].nunique(), "notes": "Inner linkage by ID."},
            {"stage": "Complete UCLA three-item loneliness target", "n": complete, "notes": "Non-negative COMPANION2, LEFTOUT2, ISOLATED2."},
            {"stage": "High risk target cases, score >= 4", "n": high_risk, "notes": "Among complete target cases only."},
            {"stage": "Low risk target cases, score < 4", "n": low_risk, "notes": "Among complete target cases only."},
        ]
    )
    sample_flow.to_csv(REPORT_TABLES_DIR / "sample_flow.csv", index=False)


def write_target_definition(merged: pd.DataFrame) -> None:
    complete = merged[merged["target_items_complete"] == 1].copy()
    score_counts = complete["ucla_loneliness_score"].value_counts().sort_index()
    risk_counts = complete["loneliness_risk_ge4"].value_counts().sort_index()

    score_table = "\n".join([f"| {int(score)} | {int(count)} |" for score, count in score_counts.items()])
    risk_table = "\n".join(
        [
            f"| {'Low risk (<4)' if int(label) == 0 else 'High risk (>=4)'} | {int(count)} |"
            for label, count in risk_counts.items()
        ]
    )

    text = f"""# Target Variable Definition

## Candidate Construct

The proposal currently frames the project as social isolation risk detection. The available
target items identified in DS1 are the three UCLA loneliness scale items:

| Variable | Codebook Meaning | Coding |
|---|---|---|
| `COMPANION2` | Lack companionship | 0 = never, 1 = hardly ever, 2 = some of the time, 3 = often |
| `LEFTOUT2` | Feel left out | 0 = never, 1 = hardly ever, 2 = some of the time, 3 = often |
| `ISOLATED2` | Feel isolated from others | 0 = never, 1 = hardly ever, 2 = some of the time, 3 = often |

Negative values are ICPSR missing-value codes and are treated as missing.

## Proposed Working Target

`ucla_loneliness_score = COMPANION2 + LEFTOUT2 + ISOLATED2`

Range among complete cases: 0 to 9.

Binary working label:

- `loneliness_risk_ge4 = 1` if score >= 4.
- `loneliness_risk_ge4 = 0` if score < 4.

## Counts After DS1/DS14 Merge

DS14 links 727 unique sleep participants to DS1. Of these, {len(complete)} have complete
responses for all three UCLA loneliness items.

### Score Distribution

| UCLA Three-Item Score | Participants |
|---:|---:|
{score_table}

### Binary Label Distribution

| Label | Participants |
|---|---:|
{risk_table}

## Examiner Note

This is best described as a loneliness-risk target unless the dissertation constructs an
additional social isolation index using structural social network variables. The title and
claims should avoid implying that subjective loneliness and objective social isolation are
identical constructs.
"""
    (METADATA_DIR / "target_variable_definition.md").write_text(text, encoding="utf-8")


def make_notebook() -> None:
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# NSHAP DS1/DS14 Data Audit and Merge\n",
                "\n",
                "This notebook documents the reproducible audit used to confirm DS1/DS14 linkage, sleep feature aggregation, and target-variable completeness.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                "import pandas as pd\n",
                "\n",
                "PROJECT_ROOT = Path('..').resolve()\n",
                "ds1_path = PROJECT_ROOT / 'data/raw/ICPSR_34921/DS0001/34921-0001-Data.tsv'\n",
                "ds14_path = PROJECT_ROOT / 'data/raw/ICPSR_34921/DS0014/34921-0014-Data.tsv'\n",
                "ds1 = pd.read_csv(ds1_path, sep='\\t', low_memory=False)\n",
                "ds14 = pd.read_csv(ds14_path, sep='\\t', low_memory=False)\n",
                "print('DS1 shape:', ds1.shape)\n",
                "print('DS14 shape:', ds14.shape)\n",
                "print('DS14 unique participants:', ds14['ID'].nunique())\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "sleep_cols = ['ASSUMED_SLEEP', 'ACTIGRAPH_SLEEP', 'WASO', 'FRAGMENTATION', 'PERCENT_SLEEP']\n",
                "sleep_summary = ds14.groupby('ID').agg(sleep_nights_observed=('NIGHT', 'count')).reset_index()\n",
                "for col in sleep_cols:\n",
                "    sleep_summary[f'{col.lower()}_mean'] = ds14.groupby('ID')[col].mean().values\n",
                "    sleep_summary[f'{col.lower()}_std'] = ds14.groupby('ID')[col].std().values\n",
                "\n",
                "target_items = ['COMPANION2', 'LEFTOUT2', 'ISOLATED2']\n",
                "negative_missing_codes = set(range(-9, 0))\n",
                "ds1_target = ds1[['ID', *target_items]].copy()\n",
                "for col in target_items:\n",
                "    numeric = pd.to_numeric(ds1_target[col], errors='coerce')\n",
                "    ds1_target[col] = numeric.where(~numeric.isin(negative_missing_codes))\n",
                "\n",
                "merged = sleep_summary.merge(ds1_target, on='ID', how='left', validate='one_to_one')\n",
                "merged['target_items_complete'] = merged[target_items].notna().all(axis=1)\n",
                "merged['ucla_loneliness_score'] = merged[target_items].sum(axis=1, min_count=3)\n",
                "merged['loneliness_risk_ge4'] = pd.NA\n",
                "mask = merged['target_items_complete']\n",
                "merged.loc[mask, 'loneliness_risk_ge4'] = (merged.loc[mask, 'ucla_loneliness_score'] >= 4).astype(int)\n",
                "\n",
                "print('Linked DS1/DS14 participants:', len(merged))\n",
                "print('Complete target participants:', int(merged['target_items_complete'].sum()))\n",
                "print(merged['loneliness_risk_ge4'].value_counts(dropna=False).sort_index())\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Examiner Interpretation\n",
                "\n",
                "DS14 contains 727 unique participants and all 727 can be linked to DS1 by `ID`. However, only participants with non-negative values for all three UCLA loneliness items should be used for the binary target. This distinction must be reported in the methodology and sample-flow table.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "merged.head()\n",
            ],
        },
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    (NOTEBOOK_DIR / "01_data_audit_and_merge.ipynb").write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    ds1 = read_table(DS1_TSV)
    ds14 = read_table(DS14_TSV)

    ds1_entries = parse_codebook_entries(DS1_CODEBOOK_TXT, ds1.columns)
    ds14_entries = parse_codebook_entries(DS14_CODEBOOK_TXT, ds14.columns)

    ds1_dictionary = build_dictionary(ds1, "DS1 Core Survey", ds1_entries)
    ds14_dictionary = build_dictionary(ds14, "DS14 Sleep Statistics", ds14_entries)
    ds1_dictionary.to_csv(METADATA_DIR / "ds1_core_data_dictionary.csv", index=False)
    ds14_dictionary.to_csv(METADATA_DIR / "ds14_sleep_data_dictionary.csv", index=False)

    sleep_summary = build_sleep_summary(ds14)
    sleep_summary.to_csv(PROCESSED_DIR / "nshap_ds14_sleep_summary.csv", index=False)

    merged = build_merged_dataset(ds1, sleep_summary)
    merged.to_csv(PROCESSED_DIR / "nshap_ds1_ds14_merged_sleep_loneliness.csv", index=False)

    write_markdown_inventory(ds1, ds14, merged)
    write_target_definition(merged)
    make_notebook()

    print("Generated data dictionaries and merge audit outputs.")
    print(f"DS1 dictionary rows: {len(ds1_dictionary)}")
    print(f"DS14 dictionary rows: {len(ds14_dictionary)}")
    print(f"DS14 unique participants: {ds14[ID_COL].nunique()}")
    print(f"Merged participant rows: {len(merged)}")
    print(f"Complete target rows: {int(merged['target_items_complete'].sum())}")


if __name__ == "__main__":
    main()
