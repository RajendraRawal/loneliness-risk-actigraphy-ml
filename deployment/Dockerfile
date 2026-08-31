FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV APP_HOST=0.0.0.0
ENV APP_PORT=5050

WORKDIR /app

COPY deployment/requirements.txt /app/deployment/requirements.txt
RUN pip install --no-cache-dir -r /app/deployment/requirements.txt

COPY src /app/src
COPY models /app/models
COPY deployment/model_card.json /app/deployment/model_card.json
COPY deployment/reference_feature_stats.json /app/deployment/reference_feature_stats.json
COPY deployment/explanation_weights.json /app/deployment/explanation_weights.json

RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/deployment/logs \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 5050

CMD ["python", "-m", "src.api.app"]
