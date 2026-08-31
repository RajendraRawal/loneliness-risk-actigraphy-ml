# Explainable ML for loneliness Risk from Actigraphy Sleep Data
## Project Aim
To build and critically evaluate an explainable machine learning pipeline that estimates loneliness Risk  using sleep quality features derived from actigraphy data, with attention to scientific validity, reproducibility, ethics, deployment quality, and limitations.

## Main Folders

- `data/raw`: original NSHAP files supplied by the student. Do not edit.
- `data/interim`: cleaned intermediate files.
- `data/processed`: modelling-ready datasets.
- `data/metadata`: data dictionaries, variable maps, cohort definitions.
- `notebooks`: exploratory analysis and examiner-facing analysis notebooks.
- `src`: reusable code for data, features, models, explainability, API, and monitoring.
- `tests`: unit and integration tests.
- `experiments`: experiment configs, logs, and results summaries.
- `reports/figures`: generated plots and diagrams.
- `reports/tables`: generated tables for the dissertation.
- `deployment`: Docker, API, and deployment files.


## Create a virtual environment
python -m venv venv
venv\Scripts\activate

## Install dependencies
pip install -r requirements.txt

## Running the API locally
python -m src.api.app
