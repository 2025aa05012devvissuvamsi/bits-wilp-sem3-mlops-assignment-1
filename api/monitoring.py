"""Prometheus metrics and one-line JSON request logs."""

import json
import logging

from prometheus_client import Counter, Histogram

REQUESTS = Counter(
    "heart_api_requests_total", "HTTP requests handled", ["method", "path", "status"]
)
LATENCY = Histogram("heart_api_request_seconds", "Request duration in seconds", ["path"])
PREDICTIONS = Counter("heart_api_predictions_total", "Predictions returned", ["label"])

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("heart_api")


def log_event(**fields) -> None:
    log.info(json.dumps(fields))
