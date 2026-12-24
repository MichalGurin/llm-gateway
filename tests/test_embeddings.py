def test_embeddings_requires_api_key(client) -> None:
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as unauthenticated:
        response = unauthenticated.post("/v1/embeddings", json={"input": "hello"})
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"


def test_embeddings_rejects_empty_or_missing_input(client) -> None:
    empty_list = client.post("/v1/embeddings", json={"input": []})
    blank_string = client.post("/v1/embeddings", json={"input": "   "})
    missing = client.post("/v1/embeddings", json={})

    assert empty_list.status_code == 422
    assert blank_string.status_code == 422
    assert missing.status_code == 422


def test_embeddings_returns_openai_compatible_response(client) -> None:
    from app.gateway.providers import EmbeddingsResult
    from tests.fakes import FakeEmbeddingsProvider

    fake = FakeEmbeddingsProvider(
        name="fake-embeddings",
        result=EmbeddingsResult(
            embeddings=[[0.1, 0.2, 0.3]],
            model="fake-embed",
            provider="fake-embeddings",
        ),
    )
    client.app.state.gateway.embeddings_provider = fake

    response = client.post(
        "/v1/embeddings",
        json={"model": "fake-embed", "input": "hello world"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["model"] == "fake-embed"
    assert len(body["data"]) == 1
    assert body["data"][0]["object"] == "embedding"
    assert body["data"][0]["index"] == 0
    assert body["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    assert fake.calls == 1
    assert fake.last_input == ["hello world"]
    assert fake.last_model == "fake-embed"


def test_embeddings_accepts_list_input(client) -> None:
    from tests.fakes import FakeEmbeddingsProvider

    fake = FakeEmbeddingsProvider()
    client.app.state.gateway.embeddings_provider = fake

    response = client.post(
        "/v1/embeddings",
        json={"model": "fake-embed", "input": ["hello", "world"]},
    )

    assert response.status_code == 200
    assert fake.last_input == ["hello", "world"]
    assert fake.last_model == "fake-embed"


def test_embeddings_rate_limit_exceeded(client) -> None:
    class FailingBucket:
        async def try_acquire(self, *, key, needed, capacity, refill_per_sec):
            return False

    service = client.app.state.gateway
    service.bucket = FailingBucket()

    response = client.post("/v1/embeddings", json={"input": "hello"})

    assert response.status_code == 429
    assert response.json()["error"]["code"] == "rate_limit_exceeded"


def test_embeddings_provider_error_maps_to_typed_gateway_error(client) -> None:
    from app.gateway.providers import ProviderError
    from tests.fakes import FakeEmbeddingsProvider

    fake = FakeEmbeddingsProvider(error=ProviderError("fake-embeddings", 503, "embeddings upstream unavailable", retryable=True))
    client.app.state.gateway.embeddings_provider = fake

    response = client.post("/v1/embeddings", json={"input": "hello"})
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "upstream_unavailable"
    assert "embeddings upstream unavailable" in response.json()["error"]["message"]
