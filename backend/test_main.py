from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend.main import (
    GenerationOutput,
    app,
    rate_limiter,
)


client = TestClient(app)


VALID_BRIEF = {
    "business_name": "Northline Coffee",
    "business_type": "Neighborhood coffee shop",
    "description": "Carefully roasted coffee and fresh pastries.",
    "design_preference": "Warm and natural",
    "email": "hello@example.com",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


@patch(
    "backend.main.call_groq",
    new=AsyncMock(
        return_value=GenerationOutput(
            title="Northline Coffee",
            html="<main><h1>Northline Coffee</h1></main>",
            css="main { color: #222; }",
            js="",
        )
    ),
)
def test_generate():
    response = client.post("/generate", json=VALID_BRIEF)
    assert response.status_code == 200
    body = response.json()
    assert body["title"] == "Northline Coffee"
    assert "<h1>" in body["html"]
    assert body["css"]


@patch(
    "backend.main.call_groq",
    new=AsyncMock(
        return_value=GenerationOutput(
            title="Northline Coffee",
            html="<main><h1>Fresh coffee</h1></main>",
            css="main { color: green; }",
            js="",
        )
    ),
)
def test_revise_accepts_aliases():
    payload = {
        **VALID_BRIEF,
        "instruction": "Make the hero text warmer",
        "current_html": "<main><h1>Old heading</h1></main>",
        "current_css": "main {}",
    }
    response = client.post("/api/revise", json=payload)
    assert response.status_code == 200
    assert "Fresh coffee" in response.json()["html"]


def test_generate_rejects_invalid_brief():
    payload = {**VALID_BRIEF, "business_name": " "}
    response = client.post("/generate", json=payload)
    assert response.status_code == 422


def test_generate_rejects_invalid_email():
    payload = {**VALID_BRIEF, "email": "not-an-email"}
    response = client.post("/generate", json=payload)
    assert response.status_code == 422


def test_rate_limit():
    original_limit = rate_limiter.limit
    original_hits = rate_limiter._hits
    rate_limiter.limit = 1
    rate_limiter._hits = __import__("collections").defaultdict(__import__("collections").deque)
    try:
        with patch("backend.main.call_groq", new=AsyncMock(
            return_value=GenerationOutput(title="Test", html="<main>Test</main>")
        )):
            first = client.post("/generate", json=VALID_BRIEF)
            second = client.post("/generate", json=VALID_BRIEF)
        assert first.status_code == 200
        assert second.status_code == 429
        assert "Retry-After" in second.headers
    finally:
        rate_limiter.limit = original_limit
        rate_limiter._hits = original_hits
