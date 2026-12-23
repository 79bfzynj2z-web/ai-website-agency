from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from backend.main import (
    GenerateRequest,
    GenerationOutput,
    app,
    build_generation_prompt,
    build_system_prompt,
    rate_limiter,
    validate_output,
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


def test_api_generate_preserves_response_contract():
    generated = GenerationOutput(
        title="Northline Coffee",
        html="<main><h1>Northline Coffee</h1></main>",
        css="main { color: #222; }",
        js="",
    )
    with patch("backend.main.call_groq", new=AsyncMock(return_value=generated)):
        response = client.post("/api/generate", json=VALID_BRIEF)

    assert response.status_code == 200
    assert set(response.json()) == {"title", "html", "css", "js", "model"}


def test_cytc_fashion_prompt_includes_editorial_direction_and_curated_images():
    brief = GenerateRequest(
        business_name="CYTC",
        business_type="Independent clothing label",
        description="A fictional clothing brand focused on considered everyday pieces.",
        design_preference="Premium editorial, sophisticated and minimal",
        email="hello@example.com",
    )

    prompt = build_generation_prompt(brief)

    assert "Business name: CYTC" in prompt
    assert "FASHION / APPAREL" in prompt
    assert "premium editorial storefront" in prompt
    assert "collections" in prompt.lower() or "collection" in prompt.lower()
    assert "https://images.unsplash.com/photo-1539109136881-3be0616acf4b" in prompt
    assert "never make up a URL" in prompt
    assert "aria-expanded/aria-controls" in build_system_prompt()
    assert "placeholder text" in build_system_prompt()


def test_industry_prompts_have_distinct_section_guidance():
    industry_cases = [
        ("Restaurant", "menu", "atmosphere"),
        ("Software platform", "product", "use cases"),
        ("Photography studio", "portfolio", "contact section"),
    ]

    for business_type, first_marker, second_marker in industry_cases:
        brief = GenerateRequest(
            **{
                **VALID_BRIEF,
                "business_type": business_type,
                "description": f"A local {business_type.lower()} serving its community.",
            }
        )
        prompt = build_generation_prompt(brief).lower()
        assert first_marker in prompt
        assert second_marker in prompt


def test_industry_detection_does_not_match_partial_words():
    brief = GenerateRequest(
        **{
            **VALID_BRIEF,
            "business_type": "Local business",
            "description": "We take a thoughtful approach to serving our neighborhood.",
        }
    )

    assert "OTHER INDUSTRY" in build_generation_prompt(brief)


def test_validate_output_requires_semantic_html_and_css():
    with pytest.raises(ValueError, match="main landmark"):
        validate_output(
            {"title": "Incomplete", "html": "<div>Just a div</div>", "css": "div {}"}
        )
    with pytest.raises(ValueError, match="missing a title, HTML, or CSS"):
        validate_output(
            {"title": "Missing CSS", "html": "<main><h1>Title</h1></main>", "css": " "}
        )


def test_validate_output_rejects_broken_internal_navigation():
    with pytest.raises(ValueError, match="broken in-page link"):
        validate_output(
            {
                "title": "Broken navigation",
                "html": '<main><h1>Title</h1><a href="#missing">Explore</a></main>',
                "css": "main { color: #222; }",
            }
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"html": "<main><h1>Title</h1><form action=\"/submit\"></form></main>"},
        {"css": "@import url('https://example.com/font.css');"},
        {"js": "fetch('https://example.com/collect');"},
    ],
)
def test_validate_output_rejects_unsupported_or_external_behavior(changes):
    output = {
        "title": "Sample",
        "html": "<main><h1>Title</h1></main>",
        "css": "main { color: #222; }",
        "js": "",
    }
    output.update(changes)
    with pytest.raises(ValueError):
        validate_output(output)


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
