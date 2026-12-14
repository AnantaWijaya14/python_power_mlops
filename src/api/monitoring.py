import logging

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily


logger = logging.getLogger(__name__)
HTTP_METHODS = {"GET", "HEAD", "POST", "OPTIONS", "PUT", "PATCH", "DELETE", "CONNECT", "TRACE"}


class ProcessMetrics:
    def __init__(self) -> None:
        self.process = psutil.Process()

    def collect(self):
        with self.process.oneshot():
            cpu = self.process.cpu_times()
            cpu_seconds = cpu.user + cpu.system
            memory_bytes = self.process.memory_info().rss

        yield GaugeMetricFamily(
            "house_price_process_resident_memory_bytes", "API process resident memory", value=memory_bytes,
        )
        yield CounterMetricFamily(
            "house_price_process_cpu_seconds", "API process user and system CPU time", value=cpu_seconds,
        )
        logger.info("system_metrics", extra={"fields": {
            "process_cpu_seconds": cpu_seconds, "process_resident_memory_bytes": memory_bytes,
        }})


class ApiMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.registry.register(ProcessMetrics())
        self.requests = Counter(
            "house_price_http_requests_total", "HTTP requests by method, route and status",
            ["method", "route", "status"], registry=self.registry,
        )
        self.duration = Histogram(
            "house_price_http_request_duration_seconds", "Time to build the HTTP response",
            ["method", "route"], registry=self.registry,
        )
        self.model_ready = Gauge(
            "house_price_model_ready", "Whether the API has loaded a price prediction model",
            registry=self.registry,
        )
        self.predicted_prices = Histogram(
            "house_price_prediction_usd", "Estimated sale prices from successful API predictions in USD",
            buckets=(50_000, 75_000, 100_000, 125_000, 150_000, 175_000, 200_000, 225_000,
                     250_000, 300_000, 350_000, 450_000, 600_000, 800_000, 1_000_000),
            registry=self.registry,
        )
        for status in ("200", "422", "500", "503"):
            self.requests.labels(method="POST", route="/predict", status=status)
        self.duration.labels(method="POST", route="/predict")

    def record(self, method: str, route: str, status: int, duration: float) -> None:
        method = method if method in HTTP_METHODS else "OTHER"
        self.requests.labels(method=method, route=route, status=str(status)).inc()
        self.duration.labels(method=method, route=route).observe(duration)

    def render(self) -> bytes:
        return generate_latest(self.registry)
