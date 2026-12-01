"""Request ids are taken or generated, echoed, bound to the context, and every
request is logged and counted by its route template."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from learnwise.application.observability import current
from learnwise.infrastructure.http_api import RequestContextMiddleware
from learnwise.infrastructure.observability import Metrics


@pytest.fixture
def setup() -> tuple[TestClient, Metrics]:
    metrics = Metrics()
    app = FastAPI()
    app.add_middleware(RequestContextMiddleware, metrics=metrics)

    @app.get("/items/{item_id}")
    async def item(item_id: str) -> dict[str, str | None]:
        return {"request_id": current().get("request_id")}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("bug")

    return TestClient(app, raise_server_exceptions=False), metrics


def test_generates_a_request_id_and_echoes_it(setup) -> None:
    client, _ = setup
    response = client.get("/items/1")
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32
    assert response.json()["request_id"] == request_id  # bound for the handler


def test_keeps_a_valid_caller_request_id(setup) -> None:
    client, _ = setup
    response = client.get("/items/1", headers={"X-Request-ID": "caller-123.a_b"})
    assert response.headers["X-Request-ID"] == "caller-123.a_b"
    assert response.json()["request_id"] == "caller-123.a_b"


@pytest.mark.parametrize("bad", ["", "x" * 65, "has space", "injecté"])
def test_replaces_an_unsafe_request_id(setup, bad: str) -> None:
    client, _ = setup
    response = client.get("/items/1", headers={"X-Request-ID": bad.encode("latin-1")})
    assert response.headers["X-Request-ID"] != bad
    assert len(response.headers["X-Request-ID"]) == 32


def test_requests_are_logged_and_counted_by_route_template(setup, caplog) -> None:
    client, metrics = setup
    caplog.set_level("INFO", logger="learnwise")
    client.get("/items/1")
    client.get("/items/2")
    client.get("/nowhere")
    client.get("/boom")

    exposition = metrics.exposition().decode()
    assert 'learnwise_http_requests_total{method="GET",route="/items/{item_id}",status="200"} 2.0' in exposition
    assert 'route="unmatched",status="404"' in exposition
    assert 'route="/boom",status="500"' in exposition

    logged = [r.fields for r in caplog.records if getattr(r, "event", None) == "http.request"]
    assert [(f["route"], f["status"]) for f in logged] == [
        ("/items/{item_id}", 200),
        ("/items/{item_id}", 200),
        ("unmatched", 404),
        ("/boom", 500),
    ]
