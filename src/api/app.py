"""Flask application for the research prototype."""

from __future__ import annotations

import logging
import os
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter

from flask import Flask, current_app, jsonify, render_template, request

from src.api.model_service import ModelService
from src.api.schemas import validate_sleep_payload


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = PROJECT_ROOT / "src" / "api" / "templates"
STATIC_DIR = PROJECT_ROOT / "src" / "api" / "static"
LOG_DIR = PROJECT_ROOT / "deployment" / "logs"


def create_app(testing: bool = False) -> Flask:
    app = Flask(__name__, template_folder=str(TEMPLATE_DIR), static_folder=str(STATIC_DIR))
    app.config["TESTING"] = testing
    service = ModelService()
    app.config["MODEL_SERVICE"] = service
    configure_logging(app, testing=testing)

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html", model_info=service.info())

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "model_loaded": True, "model_version": service.model_version})

    @app.route("/model-info", methods=["GET"])
    def model_info():
        return jsonify(service.info())

    @app.route("/predict", methods=["POST"])
    def predict():
        return handle_prediction(service, explain=False)

    @app.route("/explain", methods=["POST"])
    def explain():
        return handle_prediction(service, explain=True)

    return app


def configure_logging(app: Flask, testing: bool = False) -> None:
    app.logger.setLevel(logging.INFO)
    if testing:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(LOG_DIR / "api.log", maxBytes=1_000_000, backupCount=3)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    handler.setLevel(logging.INFO)
    app.logger.addHandler(handler)


def handle_prediction(service: ModelService, explain: bool):
    request_id = str(uuid.uuid4())
    start = perf_counter()
    payload = request.get_json(silent=True)
    validation = validate_sleep_payload(payload or {}, service.feature_columns)
    if not validation.valid:
        response = {
            "request_id": request_id,
            "errors": validation.errors,
            "warning": "No prediction was made because input validation failed.",
        }
        status = 400
    else:
        result = service.explain(validation.features) if explain else service.predict(validation.features)
        response = {"request_id": request_id, **result}
        status = 200

    elapsed_ms = round((perf_counter() - start) * 1000, 2)
    # Avoid logging raw payloads or identifiers.
    current_app.logger.info(
        "request_id=%s endpoint=%s status=%s elapsed_ms=%s",
        request_id,
        request.path,
        status,
        elapsed_ms,
    )
    return jsonify(response), status


app = create_app()


if __name__ == "__main__":
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "5050"))
    app.run(host=host, port=port, debug=False)
