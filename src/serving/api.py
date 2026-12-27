"""FastAPI service for 1D-JEPA anomaly scoring."""
from __future__ import annotations

import json
import logging
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator

from src.models.jepa_1d import build_model

logger = logging.getLogger("jepa.api")
logging.basicConfig(level=logging.INFO, format="%(message)s")

MAX_BATCH = 256


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    return value or None


class ScoreRequest(BaseModel):
    window: list[list[float]]
    conditions: list[list[float]] | list[float] | None = None

    @field_validator("window")
    @classmethod
    def validate_window(cls, v: list[list[float]]) -> list[list[float]]:
        if not v or not v[0]:
            raise ValueError("window must be a non-empty 2D array")
        width = len(v[0])
        if any(len(row) != width for row in v):
            raise ValueError("all window rows must have equal length")
        arr = np.asarray(v, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("window contains non-finite values")
        return v

    @field_validator("conditions")
    @classmethod
    def validate_conditions(cls, v):
        if v is None:
            return None
        arr = np.asarray(v, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != 3:
                raise ValueError("conditions must contain 3 operating settings")
            arr = arr.reshape(1, 3)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("conditions must have shape [3] or [T, 3]")
        if not np.isfinite(arr).all():
            raise ValueError("conditions contains non-finite values")
        return arr.tolist()


class BatchScoreRequest(BaseModel):
    windows: list[list[list[float]]]

    @field_validator("windows")
    @classmethod
    def validate_batch(cls, v):
        if not v:
            raise ValueError("windows must be non-empty")
        if len(v) > MAX_BATCH:
            raise ValueError(f"batch too large (max {MAX_BATCH})")
        return v


class ScoreResponse(BaseModel):
    score: float
    is_anomaly: bool
    threshold: float
    mode: str


class BatchScoreResponse(BaseModel):
    results: list[ScoreResponse]


class ONNXExportRequest(BaseModel):
    quantize: bool = False
    opset: int = 18


class Scorer:
    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        self.feature_names: list[str] = payload["feature_names"]
        self.mean = np.asarray(payload["norm_mean"], dtype=np.float32)
        self.std = np.asarray(payload["norm_std"], dtype=np.float32)
        self.context_len: int = payload["context_len"]
        self.future_len: int = payload["future_len"]
        self.condition_features: list[str] = payload.get("condition_features") or []
        self.condition_mean = (
            np.asarray(payload["condition_mean"], dtype=np.float32)
            if payload.get("condition_mean") is not None
            else None
        )
        self.condition_std = (
            np.asarray(payload["condition_std"], dtype=np.float32)
            if payload.get("condition_std") is not None
            else None
        )
        cfg = payload["config"]
        self.model = build_model(
            cfg["model"], in_features=len(self.feature_names),
            ema_momentum=cfg["train"]["ema_momentum"],
        )
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()
        self.modes = {
            name: {
                "mu": torch.as_tensor(mode["mu"], dtype=torch.float32),
                "prec": torch.as_tensor(mode["prec"], dtype=torch.float32),
                "threshold": float(mode["threshold"]),
            }
            for name, mode in payload["modes"].items()
        }
        threshold_override = _env("THRESHOLD")
        if threshold_override is not None:
            for mode in self.modes.values():
                mode["threshold"] = float(threshold_override)

    @torch.no_grad()
    def score(
        self,
        window: list[list[float]],
        conditions: list[list[float]] | list[float] | None = None,
    ) -> ScoreResponse:
        x = np.asarray(window, dtype=np.float32)
        n_steps, n_features = x.shape
        if n_features != len(self.feature_names):
            raise ValueError(
                f"expected {len(self.feature_names)} features, got {n_features}"
            )
        xn = (x - self.mean) / self.std
        t = torch.as_tensor(xn).unsqueeze(0)
        cond_t = None
        if conditions is not None:
            cond = np.asarray(conditions, dtype=np.float32)
            if cond.ndim == 1:
                cond = cond.reshape(1, -1)
            if self.condition_mean is not None and self.condition_std is not None:
                cond = (cond - self.condition_mean) / self.condition_std
            cond_t = torch.as_tensor(cond).unsqueeze(0)
        if n_steps == self.context_len:
            mode = "latent_surprise"
            z = self.model.pool_predictions(self.model.predict(t, cond_t))[0]
        elif n_steps == self.context_len + self.future_len:
            mode = "target_surprise"
            z = self.model.encode_target(t[:, self.context_len:], cond_t).mean(dim=1)[0]
        else:
            raise ValueError(
                f"window must have {self.context_len} steps (latent mode) or "
                f"{self.context_len + self.future_len} steps (target mode), got {n_steps}"
            )
        stats = self.modes[mode]
        d = z - stats["mu"]
        value = float(torch.dot(d, stats["prec"] @ d))
        return ScoreResponse(
            score=value,
            is_anomaly=value >= stats["threshold"],
            threshold=stats["threshold"],
            mode=mode,
        )


def create_app(checkpoint_path: str | Path | None = None) -> FastAPI:
    path = Path(
        checkpoint_path
        or _env("MODEL_PATH")
        or _env("JEPA_CHECKPOINT")
        or "data/checkpoints/serving.pt"
    )
    state: dict[str, Any] = {"path": path}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        state["scorer"] = Scorer(torch.load(path, map_location="cpu", weights_only=False))
        yield
        state.clear()

    app = FastAPI(title="1D-JEPA Anomaly Detection API", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _json_safe(jsonable_encoder(exc.errors()))},
        )

    @app.middleware("http")
    async def timing(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        logger.info(json.dumps({
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "ms": round(elapsed_ms, 2),
        }))
        return response

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok" if "scorer" in state else "loading"}

    @app.get("/model")
    def model_info() -> dict:
        if "scorer" not in state:
            raise HTTPException(503, "model not loaded")
        scorer: Scorer = state["scorer"]
        payload = scorer.payload
        return {
            "source_checkpoint": payload.get("source_checkpoint"),
            "epoch": payload.get("source_epoch"),
            "features": scorer.feature_names,
            "condition_features": scorer.condition_features,
            "conditions_enabled": scorer.model.condition_encoder is not None,
            "horizons": list(scorer.model.horizons) if scorer.model.horizons else None,
            "context_len": scorer.context_len,
            "future_len": scorer.future_len,
            "modes": {name: {"threshold": m["threshold"]} for name, m in scorer.modes.items()},
            "metrics": payload.get("metrics", {}),
        }

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        if "scorer" not in state:
            raise HTTPException(503, "model not loaded")
        try:
            return state["scorer"].score(request.window, request.conditions)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/score/batch", response_model=BatchScoreResponse)
    def score_batch(request: BatchScoreRequest) -> BatchScoreResponse:
        if "scorer" not in state:
            raise HTTPException(503, "model not loaded")
        results = []
        for i, window in enumerate(request.windows):
            try:
                results.append(state["scorer"].score(window))
            except ValueError as exc:
                raise HTTPException(422, f"window {i}: {exc}") from exc
        return BatchScoreResponse(results=results)

    @app.post("/export/onnx")
    def export_model_onnx(request: ONNXExportRequest) -> dict:
        if "scorer" not in state:
            raise HTTPException(503, "model not loaded")
        try:
            from src.serving.export_onnx import export_serving_onnx
        except ImportError as exc:
            raise HTTPException(503, "ONNX export dependencies unavailable") from exc
        out_dir = Path("data/exports")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / ("jepa_model_int8.onnx" if request.quantize else "jepa_model.onnx")
        try:
            return export_serving_onnx(
                state["path"], out_path, quantize=request.quantize, opset=request.opset
            )
        except ImportError as exc:
            raise HTTPException(503, "ONNX export dependencies unavailable") from exc

    @app.post("/reload")
    def reload(x_api_key: str | None = Header(default=None)) -> dict:
        expected = _env("JEPA_API_KEY") or _env("API_KEY")
        if not expected:
            raise HTTPException(503, "reload disabled: API_KEY/JEPA_API_KEY is not set")
        if x_api_key != expected:
            raise HTTPException(401, "invalid API key")
        state["scorer"] = Scorer(torch.load(state["path"], map_location="cpu", weights_only=False))
        return {"reloaded": str(state["path"])}

    return app


app = create_app()
