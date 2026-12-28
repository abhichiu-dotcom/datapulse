import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="datapulse-test-")
os.environ.setdefault("DATAPULSE_DATABASE_URL", f"sqlite:///{_tmp}/test.db")
os.environ["DATAPULSE_STORAGE_DIR"] = f"{_tmp}/storage"
os.environ["DATAPULSE_LLM_PROVIDER"] = "none"

import time  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def _app():
    with TestClient(app) as c:
        yield c


def new_client() -> TestClient:
    c = TestClient(app)
    c.post("/api/session")
    return c


@pytest.fixture
def client(_app):
    return new_client()


@pytest.fixture
def other(_app):
    return new_client()


@pytest.fixture
def demo_id(client):
    return client.post("/api/datasets/demo", json={"key": "retention"}).json()["id"]


def wait(client, experiment_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        s = client.get(f"/api/experiments/{experiment_id}/status").json()
        if s["status"] in ("done", "failed"):
            return s
        time.sleep(0.1)
    raise AssertionError("experiment timed out")
