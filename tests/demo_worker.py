"""Run with python -m unittest tests.demo_worker. No network or real key needed."""
import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

import demo


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, ANTHROPIC_API_KEY="fake-key"))
        self.calls = []
        self.answer = {"events": [{"label": "PICKED_UP", "location": "裕廊"},
                                  {"label": "DROPPED_OFF", "location": None}]}
        self.stop = "end_turn"
        self.status = 200
        self.timeout = False

        def respond(r):
            self.calls.append(r)
            if self.timeout:
                raise httpx.ReadTimeout("private detail")
            return httpx.Response(self.status, json={
                "stop_reason": self.stop,
                "content": [{"type": "text", "text": json.dumps(self.answer)}],
            })

        original = httpx.AsyncClient
        self.enterContext(patch.object(demo.httpx, "AsyncClient",
                                       side_effect=lambda **kw: original(
                                           transport=httpx.MockTransport(respond), **kw)))
        self.client = self.enterContext(TestClient(demo.app))

    def send(self):
        return self.client.post("/infer", json={"text": "PO done 裕廊, DO done"})

    def test_request_and_response(self):
        self.assertEqual(self.send().json(), self.answer)
        req, = self.calls
        self.assertEqual(str(req.url), "https://api.anthropic.com/v1/messages")
        self.assertEqual(req.headers["x-api-key"], "fake-key")
        body = json.loads(req.content)
        self.assertEqual(body["model"], "claude-sonnet-5-5")
        self.assertEqual(body["messages"], [{"role": "user", "content": "PO done 裕廊, DO done"}])
        self.assertEqual(body["output_config"]["format"]["type"], "json_schema")

    def test_empty(self):
        self.answer = {"events": []}
        self.assertEqual(self.client.post("/infer", json={"text": "pls PO"}).json(), self.answer)

    def test_local_only(self):
        self.assertEqual(self.client.get("/healthz").status_code, 200)
        for data in [{}, {"text": " "}, {"text": "x"*4097}, {"text": "x", "key": "secret"}]:
            self.assertEqual(self.client.post("/infer", json=data).status_code, 422)
        self.assertFalse(self.calls)

    def test_bad_upstream(self):
        for event in [{"label": "UNKNOWN", "location": None},
                      {"label": "PICKED_UP", "location": "Bedok"},
                      {"label": "PICKED_UP"}]:
            self.answer = {"events": [event]}
            self.assertEqual(self.send().status_code, 502)
        self.stop = "max_tokens"
        self.answer = {"events": []}
        self.assertEqual(self.send().status_code, 502)

    def test_provider_errors(self):
        for self.status, expected in [(401, 502), (429, 503), (529, 503)]:
            self.assertEqual(self.send().status_code, expected)
        self.timeout = True
        self.assertEqual(self.send().status_code, 504)


if __name__ == "__main__":
    unittest.main()
