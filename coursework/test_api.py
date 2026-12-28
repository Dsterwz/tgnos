"""Run with python -m unittest test_api."""
import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from api import app


class Workflow(unittest.TestCase):
    def test_decision(self) -> None:
        """Check validation, immutable prediction and manual review."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"DB_PATH": folder+"/test.db"}):
            client = TestClient(app)
            assert client.get("/api/metrics").json()["count"] == 0
            for text in ["  ", "x"*251]:
                assert client.post("/api/items", json={"text":text}).status_code == 422
            pred = client.post("/api/items", json={"text":"Можно забрать самому?"}).json()
            assert pred["review"]
            assert client.put("/api/items/1", params={"label":"?"}).status_code == 422
            assert client.put("/api/items/1", params={"label":"Доставка"}).is_success
            item = client.get("/api/items").json()["rows"][0]
            assert item["final"] == "Доставка" and item["label"] == pred["label"]
            metrics = client.get("/api/metrics").json()
            assert metrics["count"] == metrics["refusal_rate"] == 1
            assert metrics["p95_ms"] > 0
