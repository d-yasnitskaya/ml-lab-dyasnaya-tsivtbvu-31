"""Тесты сервиса (этап 5). Запуск: uv run pytest -m api

Добавьте минимум два своих теста: 422 на неверный тип или значение вне диапазона,
422 на лишнее поле, необязательное поле без значения, заголовок X-Process-Time-Ms,
одинаковый ответ на одинаковый запрос.
"""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.api

EXAMPLE = pd.read_csv("data/sample.csv")[
    [f"feature_{i}" for i in range(512)]
].iloc[0].to_dict()


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    from mlproject.api import app

    with TestClient(app) as c:  # with — чтобы отработал lifespan и загрузилась модель
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in range(37)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"]


def test_predict_negative_feature(client):
    data = EXAMPLE.copy()
    data["feature_0"] = -1

    r = client.post("/predict", json=data)
    assert r.status_code == 422


def test_predict_extra_field(client):
    data = EXAMPLE.copy()
    data["unknown_feature"] = 1

    r = client.post("/predict", json=data)
    assert r.status_code == 422
