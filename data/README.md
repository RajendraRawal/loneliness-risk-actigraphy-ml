# Data Folder Guide

Place NSHAP files here only if you are permitted to use them under your data access conditions.

## Folder Rules

- `raw`: original files exactly as downloaded or supplied.
- `interim`: cleaned files created during preprocessing.
- `processed`: final modelling datasets.
- `metadata`: variable maps, data dictionaries, cohort definitions, and notes.

## Required Metadata

Before modelling, create:

1. NSHAP wave and file inventory.
2. Variable list for actigraphy and sleep quality.
3. Variable list for social isolation risk.
4. Inclusion and exclusion criteria.
5. Missingness summary.
6. Data governance and ethics notes.

## Important

Do not overwrite raw data. All transformations should be scripted in `src/data` or documented notebooks.

