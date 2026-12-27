import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.models.jepa_1d import build_model
from src.serving.api import create_app

D = 16
CONTEXT, FUTURE, FEATURES = 8, 4, 3


def make_payload(tmp_path):
    cfg = {
        "model": {
            "patch_size": 2, "embed_dim": D, "encoder_depth": 1, "nhead": 2,
            "dim_feedforward": 32, "predictor_depth": 1, "n_future": 2, "dropout": 0.0,
        },
        "train": {"ema_momentum": 0.9},
    }
    torch.manual_seed(0)
    model = build_model(cfg["model"], in_features=FEATURES, ema_momentum=0.9)
    mu = torch.randn(D)
    payload = {
        "model_state": model.state_dict(),
        "config": cfg,
        "feature_names": ["s1", "s2", "s3"],
        "norm_mean": [0.0, 0.0, 0.0],
        "norm_std": [1.0, 1.0, 1.0],
        "context_len": CONTEXT,
        "future_len": FUTURE,
        "modes": {
            "latent_surprise": {"mu": mu.tolist(), "prec": torch.eye(D).tolist(), "threshold": 0.0},
            "target_surprise": {"mu": mu.tolist(), "prec": torch.eye(D).tolist(), "threshold": 1e12},
        },
        "source_checkpoint": "test",
        "source_epoch": 0,
        "metrics": {"val_auroc": 0.9},
    }
    path = tmp_path / "serving.pt"
    torch.save(payload, path)
    return path, payload, model, mu


@pytest.fixture()
def client(tmp_path):
    path, payload, model, mu = make_payload(tmp_path)
    with TestClient(create_app(path)) as c:
        yield c, payload, model, mu


def test_health(client):
    c, *_ = client
    assert c.get("/health").json()["status"] == "ok"


def test_model_info(client):
    c, *_ = client
    body = c.get("/model").json()
    assert body["context_len"] == CONTEXT
    assert "latent_surprise" in body["modes"]


def test_conditioned_multihorizon_checkpoint(tmp_path):
    cfg = {
        "model": {
            "patch_size": 2, "embed_dim": D, "encoder_depth": 1, "nhead": 2,
            "dim_feedforward": 32, "predictor_depth": 1, "n_future": 5,
            "dropout": 0.0, "n_conditions": 3, "horizons": [5, 10, 20],
        },
        "train": {"ema_momentum": 0.9},
    }
    torch.manual_seed(1)
    model = build_model(cfg["model"], in_features=FEATURES, ema_momentum=0.9)
    mu = torch.randn(D)
    payload = {
        "model_state": model.state_dict(),
        "config": cfg,
        "feature_names": ["s1", "s2", "s3"],
        "norm_mean": [0.0, 0.0, 0.0],
        "norm_std": [1.0, 1.0, 1.0],
        "context_len": CONTEXT,
        "future_len": 20,
        "modes": {
            "latent_surprise": {"mu": mu.tolist(), "prec": torch.eye(D).tolist(), "threshold": 0.0},
            "target_surprise": {"mu": mu.tolist(), "prec": torch.eye(D).tolist(), "threshold": 1e12},
        },
    }
    path = tmp_path / "conditioned.pt"
    torch.save(payload, path)
    with TestClient(create_app(path)) as c:
        info = c.get("/model").json()
        assert info["conditions_enabled"] is True
        assert info["horizons"] == [5, 10, 20]
        r = c.post(
            "/score",
            json={
                "window": np.zeros((CONTEXT, FEATURES)).tolist(),
                "conditions": [0.0, 0.0, 0.0],
            },
        )
        assert r.status_code == 200


def test_score_context_window(client):
    c, payload, model, mu = client
    window = np.random.default_rng(1).normal(size=(CONTEXT, FEATURES)).tolist()
    r = c.post("/score", json={"window": window})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "latent_surprise"
    assert body["is_anomaly"] is True
    assert body["threshold"] == 0.0

    t = torch.as_tensor(np.asarray(window, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        z = model.predictor(model.context_encoder(t)).mean(dim=1)[0]
    d = z - mu
    expected = float(d @ d)
    assert body["score"] == pytest.approx(expected, rel=1e-4)


def test_score_is_deterministic(client):
    c, *_ = client
    window = np.ones((CONTEXT, FEATURES)).tolist()
    a = c.post("/score", json={"window": window}).json()["score"]
    b = c.post("/score", json={"window": window}).json()["score"]
    assert a == b


def test_score_future_window_uses_target_mode(client):
    c, *_ = client
    window = np.random.default_rng(2).normal(size=(CONTEXT + FUTURE, FEATURES)).tolist()
    r = c.post("/score", json={"window": window})
    assert r.status_code == 200
    assert r.json()["mode"] == "target_surprise"
    assert r.json()["is_anomaly"] is False


def test_invalid_shapes_and_values(client):
    c, *_ = client
    assert c.post("/score", json={"window": np.zeros((CONTEXT, 2)).tolist()}).status_code == 422
    assert c.post("/score", json={"window": np.zeros((5, FEATURES)).tolist()}).status_code == 422
    bad = np.zeros((CONTEXT, FEATURES)).tolist()
    bad[0][0] = float("nan")
    import json
    r = c.post("/score", content=json.dumps({"window": bad}),
               headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_batch(client):
    c, *_ = client
    w = np.zeros((CONTEXT, FEATURES)).tolist()
    r = c.post("/score/batch", json={"windows": [w, w]})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2


def test_score_accepts_conditions(client):
    c, *_ = client
    window = np.ones((CONTEXT, FEATURES)).tolist()
    base = c.post("/score", json={"window": window}).json()["score"]
    conditioned = c.post(
        "/score",
        json={"window": window, "conditions": [[0.0, 0.0, 0.0]] * CONTEXT},
    ).json()["score"]
    assert conditioned == base
    assert c.post(
        "/score", json={"window": window, "conditions": [0.0, 0.0]}
    ).status_code == 422


def test_export_onnx_endpoint(client, monkeypatch):
    c, *_ = client
    import src.serving.export_onnx as export_module

    calls = {}

    def fake_export(checkpoint, out, quantize=False, opset=18):
        calls.update(checkpoint=checkpoint, out=out, quantize=quantize, opset=opset)
        return {"onnx": "fake.onnx", "quantized": None, "opset": opset}

    monkeypatch.setattr(export_module, "export_serving_onnx", fake_export)
    r = c.post("/export/onnx", json={"quantize": False, "opset": 18})
    assert r.status_code == 200
    assert r.json()["onnx"] == "fake.onnx"
    assert calls["quantize"] is False


def test_reload_requires_api_key(client, monkeypatch):
    c, *_ = client
    monkeypatch.delenv("JEPA_API_KEY", raising=False)
    assert c.post("/reload").status_code == 503
    monkeypatch.setenv("JEPA_API_KEY", "secret")
    assert c.post("/reload", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/reload", headers={"X-API-Key": "secret"}).status_code == 200
