# API Specification

Base URL: `http://127.0.0.1:5050`

Service purpose: local MSc research prototype for demonstrating sleep-based loneliness-risk prediction and explanation. The API must not be used for clinical diagnosis or autonomous care decisions.

## GET `/health`

Returns service health and model version.

## GET `/model-info`

Returns feature names, model card, limitations, and research warning.

## POST `/predict`

Returns a risk probability and label.

Status codes:

- `200`: prediction returned.
- `400`: validation failed; no prediction made.

Required fields:

- `assumed_sleep_mean`
- `actigraph_sleep_mean`
- `waso_mean`
- `fragmentation_mean`
- `percent_sleep_mean`

Optional fields:

- `assumed_sleep_std`
- `actigraph_sleep_std`
- `waso_std`
- `fragmentation_std`
- `percent_sleep_std`

Example request:

```json
{
  "assumed_sleep_mean": 470,
  "actigraph_sleep_mean": 430,
  "waso_mean": 40,
  "fragmentation_mean": 15,
  "percent_sleep_mean": 91,
  "assumed_sleep_std": 70,
  "actigraph_sleep_std": 65,
  "waso_std": 25,
  "fragmentation_std": 7,
  "percent_sleep_std": 5
}
```

## POST `/explain`

Returns the prediction plus heuristic top contributors based on Step 6 global permutation weights and deviation from training medians.

Important: this is not SHAP and not a causal explanation.

Example prediction response:

```json
{
  "model_version": "EXP-STEP5-PRIMARY-SLEEP/k_nearest_neighbours",
  "model_name": "K-Nearest Neighbours",
  "risk_probability": 0.389635,
  "threshold": 0.193302,
  "risk_label": "higher_risk",
  "warning": "Research prototype only..."
}
```

Validation rules:

- No participant ID is accepted or required.
- Mean sleep fields are required.
- Variability fields are optional; missing variability values are represented with missingness indicators.
- Numeric values must be finite and within plausible ranges.
