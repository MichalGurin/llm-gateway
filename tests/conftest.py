from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

TEST_API_KEY = "test-gateway-api-key-that-is-at-least-32-chars"


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    monkeypatch.setattr(settings, "GATEWAY_API_KEY", TEST_API_KEY)
    with TestClient(app, headers={"Authorization": f"Bearer {TEST_API_KEY}"}) as test_client:
        yield test_client
