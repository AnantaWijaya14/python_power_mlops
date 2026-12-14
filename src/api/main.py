import logging
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.monitoring import ApiMetrics
from src.api.schemas import ErrorResponse, HouseFeatures, PredictionResponse
from src.models.model import load_model
from src.utils.config import Settings, load_settings
from src.utils.logger import configure_logging


logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    metrics = ApiMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging(settings.log_level)
        app.state.model = None
        try:
            app.state.model = load_model(settings.model_path)
            logger.info("model_loaded", extra={"fields": {"run_id": app.state.model.run_id}})
        except Exception:
            logger.exception("model_load_failed", extra={"fields": {"model_path": str(settings.model_path)}})
        metrics.model_ready.set(int(app.state.model is not None))
        yield

    app = FastAPI(title="Ames House Price API", version="1.0.0", lifespan=lifespan)

    def error_response(request: Request, status: int, detail, headers=None) -> JSONResponse:
        body = ErrorResponse(detail=detail, request_id=request.state.request_id)
        return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        started = perf_counter()
        request_id = uuid4().hex
        request.state.request_id = request_id
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("request_failed", extra={"fields": {"request_id": request_id}})
            response = error_response(request, 500, "Internal server error")

        response.headers["X-Request-ID"] = request_id
        route = getattr(request.scope.get("route"), "path", "unmatched")
        if route != "/metrics":
            duration = perf_counter() - started
            model = request.app.state.model
            metrics.record(request.method, route, response.status_code, duration)
            logger.info("prediction_request" if route == "/predict" else "http_request", extra={"fields": {
                "request_id": request_id, "method": request.method, "route": route,
                "status": response.status_code, "duration_ms": round(duration * 1000, 3),
                "run_id": model.run_id if model else None,
            }})
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        detail = [{"loc": error["loc"], "msg": error["msg"]} for error in exc.errors()]
        return error_response(request, 422, detail)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return error_response(request, exc.status_code, exc.detail, exc.headers)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", responses={503: {"model": ErrorResponse}})
    def readiness(request: Request) -> dict[str, str]:
        model = request.app.state.model
        if model is None:
            raise HTTPException(503, "Model is unavailable")
        return {"status": "ready", "model_run_id": model.run_id}

    @app.post("/predict", response_model=PredictionResponse, responses={
        422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
    })
    def predict(payload: HouseFeatures, request: Request) -> PredictionResponse:
        model = request.app.state.model
        if model is None:
            raise HTTPException(503, "Model is unavailable")
        features = pd.DataFrame([payload.model_dump(by_alias=True, exclude_none=True)])
        price = float(model.predict(features)[0])
        prediction = PredictionResponse(sale_price=round(price, 2), model_run_id=model.run_id)
        metrics.predicted_prices.observe(prediction.sale_price)
        return prediction

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> Response:
        return Response(content=metrics.render(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    return app


app = create_app()
