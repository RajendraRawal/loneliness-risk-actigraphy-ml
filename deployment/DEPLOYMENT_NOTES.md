# Deployment Notes

## Status

This is a research prototype for MSc dissertation demonstration. It is not a clinical product.

## Local Run

From the project root:

```powershell
python -m src.api.app
```

Open:

```text
http://127.0.0.1:5050
```

## Docker Run

From the project root:

```powershell
docker compose -f deployment/docker-compose.yml up --build
```

The container binds to `0.0.0.0:5050` through `APP_HOST` and `APP_PORT`. Local non-container runs default to `127.0.0.1:5050`.

## Architecture

```mermaid
flowchart LR
    A[Dashboard or API client] --> B[Flask routes]
    B --> C[Input validation]
    C --> D[Saved KNN model bundle]
    D --> E[Prediction response]
    C --> F[Explanation profile]
    F --> E
    B --> G[Rotating logs]
```

## Security Controls Implemented

- No participant ID is required in API requests.
- Raw request bodies are not logged.
- Rotating log file under `deployment/logs`.
- Security headers: `X-Content-Type-Options`, `X-Frame-Options`, and `Cache-Control`.
- Input validation with numeric range checks.
- Model card and limitations returned by `/model-info`.

## Important Limitations

- Step 5 model performance is weak: ROC-AUC 0.536, PR-AUC 0.475.
- The target is loneliness risk, not objective social isolation.
- The explanation endpoint is heuristic and not causal.
- The app is suitable only for research demonstration and dissertation assessment.

## Recommended Production Improvements

- Serve through a production WSGI server such as Gunicorn or Waitress.
- Add authentication and rate limiting.
- Add structured JSON logging and monitoring.
- Add model drift monitoring.
- Run container vulnerability scans.
- Replace local filesystem logs with centralised observability.
- Add CI/CD with tests and image build checks.
- Add API versioning, OpenAPI documentation, and explicit model rollback procedures.
